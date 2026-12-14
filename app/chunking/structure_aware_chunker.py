
import re
from typing import Any


# --------------------------------------------------
# CHUNKING CONFIGURATION
# --------------------------------------------------

DEFAULT_MAX_WORDS = 400
DEFAULT_OVERLAP_WORDS = 50

SUPPORTED_CONTENT_TYPES = {
    "heading",
    "paragraph",
    "list",
    "table",
    "code",
}


# --------------------------------------------------
# VALIDATION
# --------------------------------------------------

class ChunkingError(Exception):
    """Raised when document content cannot be chunked safely."""


def _validate_document(document: dict) -> None:
    """Validate the minimum document structure required for chunking."""

    if not isinstance(document, dict):
        raise ChunkingError("Document must be a dictionary.")

    required_fields = {
        "doc_id",
        "title",
        "department",
        "file_name",
        "file_type",
        "source_path",
        "sensitivity",
        "allowed_roles",
        "blocks",
    }

    missing_fields = required_fields - document.keys()

    if missing_fields:
        raise ChunkingError(
            f"Document is missing required fields: {sorted(missing_fields)}"
        )

    for field in (
        "doc_id",
        "title",
        "department",
        "file_name",
        "file_type",
        "source_path",
        "sensitivity",
    ):
        if not isinstance(document[field], str) or not document[field].strip():
            raise ChunkingError(
                f"Document field '{field}' must be a non-empty string."
            )

    if not isinstance(document["allowed_roles"], list):
        raise ChunkingError(
            "Document allowed_roles must be a list."
        )

    if not all(
        isinstance(role, str) and role.strip()
        for role in document["allowed_roles"]
    ):
        raise ChunkingError(
            "Every allowed role must be a non-empty string."
        )

    if not isinstance(document["blocks"], list):
        raise ChunkingError(
            "Document blocks must be a list."
        )


def _validate_block(block: dict, index: int) -> None:
    """Validate an individual structural block."""

    if not isinstance(block, dict):
        raise ChunkingError(
            f"Block at index {index} must be a dictionary."
        )

    if "content" not in block:
        raise ChunkingError(
            f"Block at index {index} is missing content."
        )

    if not isinstance(block["content"], str):
        raise ChunkingError(
            f"Block content at index {index} must be a string."
        )

    content_type = block.get("content_type")

    if content_type not in SUPPORTED_CONTENT_TYPES:
        raise ChunkingError(
            f"Unsupported content type at block {index}: {content_type}"
        )

    heading_path = block.get("heading_path", [])

    if not isinstance(heading_path, list) or not all(
        isinstance(item, str) for item in heading_path
    ):
        raise ChunkingError(
            f"Invalid heading_path at block index {index}."
        )

    if content_type == "table":
        rows = block.get("rows")

        if rows is not None and (
            not isinstance(rows, list)
            or not all(
                isinstance(row, list)
                and all(isinstance(cell, str) for cell in row)
                for row in rows
            )
        ):
            raise ChunkingError(
                f"Invalid table rows at block index {index}."
            )


# --------------------------------------------------
# TEXT UTILITIES
# --------------------------------------------------

def _word_count(text: str) -> int:
    """Count whitespace-separated words."""

    return len(text.split())


def _format_heading_path(heading_path: list[str]) -> str:
    """Convert a heading hierarchy into a readable string."""

    return " > ".join(
        heading.strip()
        for heading in heading_path
        if heading.strip()
    )


def _build_contextual_content(
    content: str,
    heading_path: list[str],
) -> str:
    """Prefix content with its section context for retrieval."""

    heading = _format_heading_path(heading_path)

    if heading:
        return f"Section: {heading}\n\n{content.strip()}"

    return content.strip()


# --------------------------------------------------
# OVERSIZED TEXT SPLITTING
# --------------------------------------------------

def _split_text(
    text: str,
    max_words: int,
    overlap_words: int,
) -> list[str]:
    """
    Split oversized text into word-based pieces.

    This is a fallback for oversized sections only.
    Normal content remains grouped by document structure.
    """

    words = text.split()

    if len(words) <= max_words:
        return [text.strip()] if text.strip() else []

    chunks = []
    start = 0

    while start < len(words):
        end = min(start + max_words, len(words))

        piece = " ".join(words[start:end])

        if piece:
            chunks.append(piece)

        if end == len(words):
            break

        start = end - overlap_words

    return chunks


def _split_table_rows(
    rows: list[list[str]],
    max_words: int,
) -> list[list[list[str]]]:
    """
    Split large tables at row boundaries.

    The first row is treated as the header and repeated in
    subsequent table chunks when possible.
    """

    if not rows:
        return []

    header = rows[0]
    data_rows = rows[1:]

    chunks = []
    current_rows = [header]
    current_words = _word_count(" | ".join(header))

    for row in data_rows:
        row_words = _word_count(" | ".join(row))

        if (
            len(current_rows) > 1
            and current_words + row_words > max_words
        ):
            chunks.append(current_rows)

            current_rows = [header]
            current_words = _word_count(" | ".join(header))

        current_rows.append(row)
        current_words += row_words

    if len(current_rows) > 1 or not chunks:
        chunks.append(current_rows)

    return chunks


def _table_to_text(rows: list[list[str]]) -> str:
    """Convert table rows into readable text."""

    return "\n".join(
        " | ".join(cell.strip() for cell in row)
        for row in rows
    )


# --------------------------------------------------
# SECTION GROUPING
# --------------------------------------------------

def _group_blocks_into_sections(blocks: list[dict]) -> list[dict]:
    """
    Group content blocks under their heading hierarchy.

    A heading begins a new section. Content blocks retain their
    original order and their own heading metadata.
    """

    sections = []
    current_section = None

    for block in blocks:
        content_type = block["content_type"]
        heading_path = block.get("heading_path", [])

        if content_type == "heading":
            if current_section and current_section["blocks"]:
                sections.append(current_section)

            current_section = {
                "heading_path": list(heading_path),
                "section_title": (
                    heading_path[-1] if heading_path else block["content"]
                ),
                "blocks": [],
            }

            continue

        if current_section is None:
            current_section = {
                "heading_path": list(heading_path),
                "section_title": (
                    heading_path[-1] if heading_path else None
                ),
                "blocks": [],
            }

        # If the loader provides a changed heading path,
        # start a new section rather than mixing unrelated sections.
        elif heading_path != current_section["heading_path"]:
            if current_section["blocks"]:
                sections.append(current_section)

            current_section = {
                "heading_path": list(heading_path),
                "section_title": (
                    heading_path[-1] if heading_path else None
                ),
                "blocks": [],
            }

        current_section["blocks"].append(block)

    if current_section and current_section["blocks"]:
        sections.append(current_section)

    return sections


# --------------------------------------------------
# CHUNK CONSTRUCTION
# --------------------------------------------------

def _make_chunk(
    document: dict,
    content: str,
    heading_path: list[str],
    section_title: str | None,
    content_type: str,
    chunk_index: int,
    page_numbers: list[int],
) -> dict:
    """Create a chunk and attach its source and access metadata."""

    doc_id = document["doc_id"]

    return {
        "chunk_id": f"{doc_id}:{chunk_index:05d}",
        "doc_id": doc_id,
        "title": document["title"],
        "department": document["department"],
        "file_name": document["file_name"],
        "file_type": document["file_type"],
        "source_path": document["source_path"],
        "sensitivity": document["sensitivity"],
        "allowed_roles": list(document["allowed_roles"]),
        "heading_path": _format_heading_path(heading_path),
        "section_title": section_title,
        "content_type": content_type,
        "chunk_index": chunk_index,
        "page_numbers": sorted(set(page_numbers)),
        "content": content.strip(),
    }


def _get_page_numbers(blocks: list[dict]) -> list[int]:
    """Collect page references from PDF blocks."""

    return sorted({
        block["page_number"]
        for block in blocks
        if isinstance(block.get("page_number"), int)
    })


# --------------------------------------------------
# MAIN CHUNKING FUNCTION
# --------------------------------------------------

def chunk_document(
    document: dict,
    max_words: int = DEFAULT_MAX_WORDS,
    overlap_words: int = DEFAULT_OVERLAP_WORDS,
) -> list[dict]:
    """
    Convert a loaded document into structure-aware chunks.

    Args:
        document: Dictionary returned by load_document().
        max_words: Maximum approximate words per chunk.
        overlap_words: Overlap used when splitting oversized text.

    Returns:
        List of chunks with deterministic IDs, source metadata
        and access permissions.
    """

    _validate_document(document)

    if (
        isinstance(max_words, bool)
        or not isinstance(max_words, int)
        or max_words <= 0
    ):
        raise ValueError("max_words must be a positive integer.")

    if (
        isinstance(overlap_words, bool)
        or not isinstance(overlap_words, int)
        or overlap_words < 0
    ):
        raise ValueError("overlap_words must be a non-negative integer.")

    if overlap_words >= max_words:
        raise ValueError("overlap_words must be smaller than max_words.")

    blocks = document["blocks"]

    for index, block in enumerate(blocks):
        _validate_block(block, index)

    sections = _group_blocks_into_sections(blocks)

    chunks = []

    for section in sections:
        heading_path = section["heading_path"]
        section_title = section["section_title"]
        section_blocks = section["blocks"]

        # Tables are handled separately so rows are never split.
        if (
            len(section_blocks) == 1
            and section_blocks[0]["content_type"] == "table"
        ):
            table_block = section_blocks[0]
            rows = table_block.get("rows")

            if rows:
                table_groups = _split_table_rows(rows, max_words)

                for table_rows in table_groups:
                    table_content = _table_to_text(table_rows)
                    contextual_content = _build_contextual_content(
                        table_content,
                        heading_path,
                    )

                    chunks.append(
                        _make_chunk(
                            document=document,
                            content=contextual_content,
                            heading_path=heading_path,
                            section_title=section_title,
                            content_type="table",
                            chunk_index=len(chunks),
                            page_numbers=_get_page_numbers([table_block]),
                        )
                    )

                continue

        # Keep related blocks together within a section.
        current_parts = []
        current_types = []
        current_pages = []
        current_words = 0

        for block in section_blocks:
            block_content = block["content"].strip()

            if not block_content:
                continue

            content_type = block["content_type"]

            if content_type == "table":
                rows = block.get("rows")

                if rows:
                    block_content = _table_to_text(rows)

            block_words = _word_count(block_content)

            # Flush the current chunk before processing a table.
            if content_type == "table" and current_parts:
                combined = "\n\n".join(current_parts)
                contextual = _build_contextual_content(
                    combined,
                    heading_path,
                )

                chunks.append(
                    _make_chunk(
                        document,
                        contextual,
                        heading_path,
                        section_title,
                        "mixed" if len(set(current_types)) > 1 else current_types[0],
                        len(chunks),
                        current_pages,
                    )
                )

                current_parts = []
                current_types = []
                current_pages = []
                current_words = 0

            # Oversized tables are split by rows.
            if content_type == "table" and block.get("rows"):
                table_groups = _split_table_rows(
                    block["rows"],
                    max_words,
                )

                for table_rows in table_groups:
                    table_content = _table_to_text(table_rows)

                    chunks.append(
                        _make_chunk(
                            document,
                            _build_contextual_content(
                                table_content,
                                heading_path,
                            ),
                            heading_path,
                            section_title,
                            "table",
                            len(chunks),
                            _get_page_numbers([block]),
                        )
                    )

                continue

            # Oversized text blocks are split only when necessary.
            if block_words > max_words:
                if current_parts:
                    combined = "\n\n".join(current_parts)

                    chunks.append(
                        _make_chunk(
                            document,
                            _build_contextual_content(
                                combined,
                                heading_path,
                            ),
                            heading_path,
                            section_title,
                            (
                                "mixed"
                                if len(set(current_types)) > 1
                                else current_types[0]
                            ),
                            len(chunks),
                            current_pages,
                        )
                    )

                    current_parts = []
                    current_types = []
                    current_pages = []
                    current_words = 0

                text_pieces = _split_text(
                    block_content,
                    max_words,
                    overlap_words,
                )

                for piece in text_pieces:
                    chunks.append(
                        _make_chunk(
                            document,
                            _build_contextual_content(
                                piece,
                                heading_path,
                            ),
                            heading_path,
                            section_title,
                            content_type,
                            len(chunks),
                            _get_page_numbers([block]),
                        )
                    )

                continue

            # Start a new chunk when adding a block would exceed the target.
            if current_parts and current_words + block_words > max_words:
                combined = "\n\n".join(current_parts)

                chunks.append(
                    _make_chunk(
                        document,
                        _build_contextual_content(
                            combined,
                            heading_path,
                        ),
                        heading_path,
                        section_title,
                        (
                            "mixed"
                            if len(set(current_types)) > 1
                            else current_types[0]
                        ),
                        len(chunks),
                        current_pages,
                    )
                )

                current_parts = []
                current_types = []
                current_pages = []
                current_words = 0

            current_parts.append(block_content)
            current_types.append(content_type)
            current_words += block_words

            page_number = block.get("page_number")

            if isinstance(page_number, int):
                current_pages.append(page_number)

        # Flush remaining content in the section.
        if current_parts:
            combined = "\n\n".join(current_parts)

            chunks.append(
                _make_chunk(
                    document,
                    _build_contextual_content(
                        combined,
                        heading_path,
                    ),
                    heading_path,
                    section_title,
                    (
                        "mixed"
                        if len(set(current_types)) > 1
                        else current_types[0]
                    ),
                    len(chunks),
                    current_pages,
                )
            )

    return chunks
