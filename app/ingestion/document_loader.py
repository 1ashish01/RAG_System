
import json
import re
from pathlib import Path

from docx import Document
from docx.text.paragraph import Paragraph
from docx.table import Table
from docx.oxml.text.paragraph import CT_P
from docx.oxml.table import CT_Tbl
from pypdf import PdfReader

from app.security.access_control import normalize_access_rules


# --------------------------------------------------
# PROJECT PATHS
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DATA_DIR = (PROJECT_ROOT / "data" / "raw").resolve()
MANIFEST_PATH = PROJECT_ROOT / "data" / "document_manifest.json"

SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}


# --------------------------------------------------
# CUSTOM EXCEPTION
# --------------------------------------------------

class DocumentLoadError(Exception):
    """Raised when a document cannot be loaded or processed."""


# --------------------------------------------------
# PATH VALIDATION
# --------------------------------------------------

def _resolve_document_path(file_path: str | Path) -> Path:
    """Resolve a document path and ensure it is inside data/raw."""

    path = Path(file_path)

    if not path.is_absolute():
        path = RAW_DATA_DIR / path

    try:
        resolved_path = path.resolve(strict=True)
        resolved_path.relative_to(RAW_DATA_DIR)
    except FileNotFoundError:
        raise FileNotFoundError(f"Document not found: {file_path}")
    except ValueError:
        raise PermissionError(
            "Access denied: documents can only be loaded "
            "from the data/raw directory."
        )

    if not resolved_path.is_file():
        raise ValueError(f"Path is not a file: {file_path}")

    if resolved_path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file format: {resolved_path.suffix}. "
            f"Supported formats: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )

    return resolved_path


# --------------------------------------------------
# DOCUMENT MANIFEST
# --------------------------------------------------

def _load_manifest_entry(file_name: str) -> dict:
    """Find and validate the manifest entry for a document."""

    try:
        manifest_data = json.loads(
            MANIFEST_PATH.read_text(encoding="utf-8")
        )
    except FileNotFoundError as error:
        raise DocumentLoadError(
            "Document manifest does not exist."
        ) from error
    except json.JSONDecodeError as error:
        raise DocumentLoadError(
            f"Invalid document manifest JSON: {error}"
        ) from error

    if not isinstance(manifest_data, dict):
        raise DocumentLoadError(
            "Document manifest must contain a JSON object."
        )

    documents = manifest_data.get("documents")

    if not isinstance(documents, list):
        raise DocumentLoadError(
            "Manifest must contain a documents list."
        )

    matching_entries = [
        entry
        for entry in documents
        if isinstance(entry, dict)
        and isinstance(entry.get("file_name"), str)
        and entry["file_name"].casefold() == file_name.casefold()
    ]

    if not matching_entries:
        raise PermissionError(
            f"Access denied: {file_name} is not registered "
            "in the document manifest."
        )

    if len(matching_entries) > 1:
        raise DocumentLoadError(
            f"Duplicate manifest entries found for {file_name}."
        )

    entry = matching_entries[0]

    required_fields = {
        "doc_id",
        "title",
        "department",
        "file_name",
        "sensitivity",
        "allowed_roles",
    }

    missing_fields = required_fields - entry.keys()

    if missing_fields:
        raise DocumentLoadError(
            f"Manifest entry for {file_name} is missing fields: "
            f"{sorted(missing_fields)}"
        )

    for field in ("doc_id", "title", "department"):
        if not isinstance(entry[field], str) or not entry[field].strip():
            raise DocumentLoadError(
                f"Manifest field '{field}' must be a non-empty string."
            )

    doc_id = entry["doc_id"].strip()

    duplicate_ids = [
        item
        for item in documents
        if isinstance(item, dict)
        and isinstance(item.get("doc_id"), str)
        and item["doc_id"].strip() == doc_id
    ]

    if len(duplicate_ids) > 1:
        raise DocumentLoadError(
            f"Duplicate document ID found in manifest: {doc_id}."
        )

    try:
        access_rules = normalize_access_rules({
            "sensitivity": entry["sensitivity"],
            "allowed_roles": entry["allowed_roles"],
        })
    except (TypeError, ValueError) as error:
        raise DocumentLoadError(
            f"Invalid access rules for {file_name}: {error}"
        ) from error

    return {
        "doc_id": doc_id,
        "title": entry["title"].strip(),
        "department": entry["department"].strip().lower(),
        "sensitivity": access_rules["sensitivity"],
        "allowed_roles": access_rules["allowed_roles"],
    }


# --------------------------------------------------
# STRUCTURAL BLOCK HELPER
# --------------------------------------------------

def _make_block(
    content: str,
    content_type: str,
    heading_path: list[str],
    page_number: int | None = None,
) -> dict:
    """Create a consistently structured document block."""

    return {
        "content": content.strip(),
        "content_type": content_type,
        "heading_path": list(heading_path),
        "page_number": page_number,
    }


# --------------------------------------------------
# PDF EXTRACTION
# --------------------------------------------------

def _extract_pdf_text(file_path: Path) -> str:
    """Extract PDF text while preserving page labels."""

    reader = PdfReader(str(file_path))

    if reader.is_encrypted:
        raise DocumentLoadError(
            f"Encrypted PDF files are not supported: {file_path.name}"
        )

    pages = []

    for page_number, page in enumerate(reader.pages, start=1):
        page_text = page.extract_text() or ""

        if page_text.strip():
            pages.append(
                f"[Page {page_number}]\n{page_text.strip()}"
            )

    return "\n\n".join(pages)


def _looks_like_pdf_heading(line: str) -> bool:
    """
    Apply a conservative heuristic to identify possible PDF headings.

    PDF text extraction does not reliably preserve font sizes or styles.
    """

    line = line.strip()

    if not line or len(line) > 100:
        return False

    if line.endswith((".", "?", "!", ";", ",")):
        return False

    words = line.split()

    if len(words) > 12:
        return False

    return (
        line.isupper()
        or (len(words) <= 8 and line.istitle())
    )


def _extract_pdf_blocks(file_path: Path) -> list[dict]:
    """Extract page-aware paragraph and heading blocks from a PDF."""

    reader = PdfReader(str(file_path))

    if reader.is_encrypted:
        raise DocumentLoadError(
            f"Encrypted PDF files are not supported: {file_path.name}"
        )

    blocks = []
    heading_path = []

    for page_number, page in enumerate(reader.pages, start=1):
        page_text = page.extract_text() or ""

        if not page_text.strip():
            continue

        for paragraph in re.split(r"\n\s*\n", page_text):
            lines = [
                line.strip()
                for line in paragraph.splitlines()
                if line.strip()
            ]

            if not lines:
                continue

            if len(lines) == 1 and _looks_like_pdf_heading(lines[0]):
                heading = lines[0]
                heading_path = [heading]

                blocks.append(
                    _make_block(
                        heading,
                        "heading",
                        heading_path,
                        page_number,
                    )
                )
            else:
                blocks.append(
                    _make_block(
                        "\n".join(lines),
                        "paragraph",
                        heading_path,
                        page_number,
                    )
                )

    return blocks


# --------------------------------------------------
# DOCX EXTRACTION
# --------------------------------------------------

def _extract_docx_text(file_path: Path) -> str:
    """Extract DOCX paragraphs and tables in document order."""

    document = Document(str(file_path))
    content = []

    for element in document.element.body.iterchildren():

        if isinstance(element, CT_P):
            paragraph = Paragraph(element, document)

            if paragraph.text.strip():
                content.append(paragraph.text.strip())

        elif isinstance(element, CT_Tbl):
            table = Table(element, document)

            for row in table.rows:
                row_text = [
                    cell.text.strip().replace("\n", " ")
                    for cell in row.cells
                ]

                if any(row_text):
                    content.append(" | ".join(row_text))

    return "\n\n".join(content)


def _extract_docx_blocks(file_path: Path) -> list[dict]:
    """Extract DOCX headings, paragraphs, lists and tables."""

    document = Document(str(file_path))
    blocks = []
    heading_path = []

    for element in document.element.body.iterchildren():

        if isinstance(element, CT_P):
            paragraph = Paragraph(element, document)
            text = paragraph.text.strip()

            if not text:
                continue

            style_name = paragraph.style.name if paragraph.style else ""
            heading_match = re.fullmatch(
                r"Heading\s+([1-6])",
                style_name,
                flags=re.IGNORECASE,
            )

            if heading_match:
                level = int(heading_match.group(1))
                heading_path = heading_path[:level - 1]
                heading_path.append(text)

                blocks.append(
                    _make_block(text, "heading", heading_path)
                )

            elif "List" in style_name:
                blocks.append(
                    _make_block(text, "list", heading_path)
                )

            else:
                blocks.append(
                    _make_block(text, "paragraph", heading_path)
                )

        elif isinstance(element, CT_Tbl):
            table = Table(element, document)
            rows = []

            for row in table.rows:
                cells = [
                    cell.text.strip().replace("\n", " ")
                    for cell in row.cells
                ]

                if any(cells):
                    rows.append(cells)

            if rows:
                table_content = "\n".join(
                    " | ".join(row)
                    for row in rows
                )

                blocks.append({
                    **_make_block(
                        table_content,
                        "table",
                        heading_path,
                    ),
                    "rows": rows,
                })

    return blocks


# --------------------------------------------------
# MARKDOWN EXTRACTION
# --------------------------------------------------

def _extract_markdown_blocks(content: str) -> list[dict]:
    """Parse Markdown into headings, paragraphs, lists, code and tables."""

    lines = content.splitlines()
    blocks = []
    heading_path = []

    paragraph_lines = []
    list_lines = []
    code_lines = []
    in_code_block = False

    def flush_paragraph():
        if paragraph_lines:
            blocks.append(
                _make_block(
                    "\n".join(paragraph_lines),
                    "paragraph",
                    heading_path,
                )
            )
            paragraph_lines.clear()

    def flush_list():
        if list_lines:
            blocks.append(
                _make_block(
                    "\n".join(list_lines),
                    "list",
                    heading_path,
                )
            )
            list_lines.clear()

    def flush_code():
        if code_lines:
            blocks.append(
                _make_block(
                    "\n".join(code_lines),
                    "code",
                    heading_path,
                )
            )
            code_lines.clear()

    index = 0

    while index < len(lines):
        line = lines[index]
        stripped = line.strip()

        if stripped.startswith("```") or stripped.startswith("~~~"):
            flush_paragraph()
            flush_list()

            if in_code_block:
                flush_code()
                in_code_block = False
            else:
                in_code_block = True

            index += 1
            continue

        if in_code_block:
            code_lines.append(line)
            index += 1
            continue

        heading_match = re.match(r"^(#{1,6})\s+(.+?)\s*#*\s*$", stripped)

        if heading_match:
            flush_paragraph()
            flush_list()

            level = len(heading_match.group(1))
            heading = heading_match.group(2).strip()

            heading_path = heading_path[:level - 1]
            heading_path.append(heading)

            blocks.append(
                _make_block(
                    heading,
                    "heading",
                    heading_path,
                )
            )

            index += 1
            continue

        # Detect a Markdown table by checking for a separator row.
        if (
            "|" in stripped
            and index + 1 < len(lines)
            and re.match(
                r"^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)+\|?\s*$",
                lines[index + 1],
            )
        ):
            flush_paragraph()
            flush_list()

            table_lines = [stripped, lines[index + 1].strip()]
            index += 2

            while index < len(lines) and "|" in lines[index]:
                table_lines.append(lines[index].strip())
                index += 1

            blocks.append(
                _make_block(
                    "\n".join(table_lines),
                    "table",
                    heading_path,
                )
            )
            continue

        if re.match(r"^(\s*[-*+]|\s*\d+[.)])\s+", line):
            flush_paragraph()
            list_lines.append(stripped)
            index += 1
            continue

        if not stripped:
            flush_paragraph()
            flush_list()
            index += 1
            continue

        flush_list()
        paragraph_lines.append(line)
        index += 1

    flush_paragraph()
    flush_list()
    flush_code()

    return blocks


# --------------------------------------------------
# TXT EXTRACTION
# --------------------------------------------------

def _extract_text_file(file_path: Path) -> str:
    """Read plain text or Markdown using UTF-8 encoding."""

    return file_path.read_text(encoding="utf-8-sig")


def _extract_txt_blocks(content: str) -> list[dict]:
    """Split plain text into paragraph blocks."""

    paragraphs = re.split(r"\n\s*\n", content)

    return [
        _make_block(paragraph, "paragraph", [])
        for paragraph in paragraphs
        if paragraph.strip()
    ]


# --------------------------------------------------
# MAIN DOCUMENT LOADER
# --------------------------------------------------

def load_document(file_path: str | Path) -> dict:
    """
    Load a registered document from data/raw.

    Supported formats:
        PDF, DOCX, TXT and Markdown.

    Returns:
        Document metadata, permissions, extracted text and
        structure-aware content blocks.
    """

    resolved_path = _resolve_document_path(file_path)

    # Validate access metadata before extracting document content.
    metadata = _load_manifest_entry(resolved_path.name)

    extension = resolved_path.suffix.lower()

    try:
        if extension == ".pdf":
            content = _extract_pdf_text(resolved_path)
            blocks = _extract_pdf_blocks(resolved_path)

        elif extension == ".docx":
            content = _extract_docx_text(resolved_path)
            blocks = _extract_docx_blocks(resolved_path)

        elif extension == ".md":
            content = _extract_text_file(resolved_path)
            blocks = _extract_markdown_blocks(content)

        else:
            content = _extract_text_file(resolved_path)
            blocks = _extract_txt_blocks(content)

    except DocumentLoadError:
        raise

    except Exception as error:
        raise DocumentLoadError(
            f"Failed to extract {resolved_path.name}: {error}"
        ) from error

    return {
        **metadata,
        "file_name": resolved_path.name,
        "file_type": extension.lstrip("."),
        "source_path": resolved_path.relative_to(
            PROJECT_ROOT
        ).as_posix(),
        "content": content,
        "blocks": blocks,
    }
