
import json

import pytest
from docx import Document
from reportlab.pdfgen import canvas

from app.ingestion import document_loader


@pytest.fixture
def raw_data_dir(tmp_path, monkeypatch):
    """Create an isolated raw directory and manifest."""

    data_dir = tmp_path / "data"
    raw_dir = data_dir / "raw"
    raw_dir.mkdir(parents=True)

    manifest_path = data_dir / "document_manifest.json"
    manifest_path.write_text(
        json.dumps({"documents": []}),
        encoding="utf-8",
    )

    monkeypatch.setattr(
        document_loader, "RAW_DATA_DIR", raw_dir.resolve()
    )
    monkeypatch.setattr(
        document_loader, "PROJECT_ROOT", tmp_path.resolve()
    )
    monkeypatch.setattr(
        document_loader, "MANIFEST_PATH", manifest_path
    )

    return raw_dir


def register_document(raw_data_dir, file_name):
    """Register a test document with valid access rules."""

    manifest_path = raw_data_dir.parent / "document_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    manifest["documents"].append({
        "doc_id": f"test_{file_name.replace('.', '_')}",
        "title": "Structural Test Document",
        "department": "engineering",
        "file_name": file_name,
        "sensitivity": "internal",
        "allowed_roles": ["employee", "engineer", "executive"],
    })

    manifest_path.write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )


def test_markdown_preserves_heading_hierarchy(raw_data_dir):
    file_path = raw_data_dir / "handbook.md"
    file_path.write_text(
        "# Engineering Handbook\n\n"
        "Introduction to engineering.\n\n"
        "## Deployment\n\n"
        "Deployment requires approval.\n\n"
        "### Production\n\n"
        "Production deployments require review.",
        encoding="utf-8",
    )

    register_document(raw_data_dir, "handbook.md")
    result = document_loader.load_document("handbook.md")

    headings = [
        block for block in result["blocks"]
        if block["content_type"] == "heading"
    ]

    assert len(headings) == 3
    assert headings[0]["heading_path"] == ["Engineering Handbook"]
    assert headings[1]["heading_path"] == [
        "Engineering Handbook", "Deployment"
    ]
    assert headings[2]["heading_path"] == [
        "Engineering Handbook", "Deployment", "Production"
    ]


def test_markdown_preserves_table_and_code_blocks(raw_data_dir):
    file_path = raw_data_dir / "reference.md"
    file_path.write_text(
        "# Reference\n\n"
        "| Role | Access |\n"
        "| --- | --- |\n"
        "| Employee | Internal |\n\n"
        "```python\n"
        "print('hello')\n"
        "```",
        encoding="utf-8",
    )

    register_document(raw_data_dir, "reference.md")
    result = document_loader.load_document("reference.md")

    content_types = [
        block["content_type"] for block in result["blocks"]
    ]

    assert "table" in content_types
    assert "code" in content_types

    table_block = next(
        block for block in result["blocks"]
        if block["content_type"] == "table"
    )

    assert "Employee" in table_block["content"]
    assert "Internal" in table_block["content"]


def test_docx_preserves_heading_and_table_structure(raw_data_dir):
    file_path = raw_data_dir / "policy.docx"

    document = Document()
    document.add_heading("Employee Policy", level=1)
    document.add_heading("Annual Leave", level=2)
    document.add_paragraph("Employees receive 20 annual leave days.")

    table = document.add_table(rows=1, cols=2)
    table.rows[0].cells[0].text = "Department"
    table.rows[0].cells[1].text = "Leave Days"

    row = table.add_row()
    row.cells[0].text = "Engineering"
    row.cells[1].text = "20"

    document.save(file_path)

    register_document(raw_data_dir, "policy.docx")
    result = document_loader.load_document("policy.docx")

    headings = [
        block for block in result["blocks"]
        if block["content_type"] == "heading"
    ]

    assert headings[0]["heading_path"] == ["Employee Policy"]
    assert headings[1]["heading_path"] == [
        "Employee Policy", "Annual Leave"
    ]

    table_block = next(
        block for block in result["blocks"]
        if block["content_type"] == "table"
    )

    assert table_block["rows"] == [
        ["Department", "Leave Days"],
        ["Engineering", "20"],
    ]


def test_txt_preserves_paragraph_boundaries(raw_data_dir):
    file_path = raw_data_dir / "notes.txt"
    file_path.write_text(
        "First paragraph.\n\nSecond paragraph.",
        encoding="utf-8",
    )

    register_document(raw_data_dir, "notes.txt")
    result = document_loader.load_document("notes.txt")

    assert len(result["blocks"]) == 2
    assert all(
        block["content_type"] == "paragraph"
        for block in result["blocks"]
    )
    assert result["blocks"][0]["content"] == "First paragraph."
    assert result["blocks"][1]["content"] == "Second paragraph."


def test_pdf_blocks_preserve_page_numbers(raw_data_dir):
    file_path = raw_data_dir / "report.pdf"

    pdf = canvas.Canvas(str(file_path))
    pdf.drawString(72, 750, "Finance Report")
    pdf.drawString(72, 720, "Annual revenue was 50 million rupees.")
    pdf.showPage()
    pdf.drawString(72, 750, "Second Page")
    pdf.drawString(72, 720, "Additional information.")
    pdf.save()

    register_document(raw_data_dir, "report.pdf")
    result = document_loader.load_document("report.pdf")

    assert result["blocks"]
    assert all(
        block["page_number"] is not None
        for block in result["blocks"]
    )

    page_numbers = {
        block["page_number"] for block in result["blocks"]
    }

    assert page_numbers == {1, 2}
