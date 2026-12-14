
import json

import pytest
from docx import Document
from reportlab.pdfgen import canvas

from app.ingestion import document_loader


# --------------------------------------------------
# TEST FIXTURES AND HELPERS
# --------------------------------------------------

@pytest.fixture
def raw_data_dir(tmp_path, monkeypatch):
    """Create isolated data directories and a temporary manifest."""

    data_dir = tmp_path / "data"
    raw_dir = data_dir / "raw"

    raw_dir.mkdir(parents=True)

    manifest_path = data_dir / "document_manifest.json"

    manifest_path.write_text(
        json.dumps({"documents": []}),
        encoding="utf-8",
    )

    monkeypatch.setattr(document_loader, "RAW_DATA_DIR", raw_dir.resolve())
    monkeypatch.setattr(document_loader, "PROJECT_ROOT", tmp_path.resolve())
    monkeypatch.setattr(document_loader, "MANIFEST_PATH", manifest_path)

    return raw_dir


def register_document(
    raw_data_dir,
    file_name,
    doc_id="test_document",
    title="Test Document",
    department="engineering",
    sensitivity="internal",
    allowed_roles=None,
):
    """Register a document in the temporary manifest."""

    if allowed_roles is None:
        allowed_roles = ["employee", "engineer", "executive"]

    manifest_path = raw_data_dir.parent / "document_manifest.json"

    manifest = json.loads(
        manifest_path.read_text(encoding="utf-8")
    )

    manifest["documents"].append({
        "doc_id": doc_id,
        "title": title,
        "department": department,
        "file_name": file_name,
        "sensitivity": sensitivity,
        "allowed_roles": allowed_roles,
    })

    manifest_path.write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )


def create_docx(file_path):
    """Create a DOCX document containing a paragraph and a table."""

    document = Document()

    document.add_heading("Employee Policy", level=1)
    document.add_paragraph("Employees receive 20 annual leave days.")

    table = document.add_table(rows=1, cols=2)
    table.rows[0].cells[0].text = "Department"
    table.rows[0].cells[1].text = "Leave Days"

    row = table.add_row()
    row.cells[0].text = "Engineering"
    row.cells[1].text = "20"

    document.save(file_path)


def create_pdf(file_path):
    """Create a simple PDF document containing extractable text."""

    pdf = canvas.Canvas(str(file_path))
    pdf.drawString(72, 750, "Company Finance Report")
    pdf.drawString(72, 720, "Annual revenue for 2026 was 50 million rupees.")
    pdf.save()


# --------------------------------------------------
# DOCUMENT FORMAT TESTS
# --------------------------------------------------

def test_load_txt_document(raw_data_dir):
    file_path = raw_data_dir / "sample.txt"
    file_path.write_text(
        "RAG retrieves relevant document information.",
        encoding="utf-8",
    )

    register_document(
        raw_data_dir,
        "sample.txt",
        doc_id="engineering_rag_guide",
        title="RAG Engineering Guide",
    )

    result = document_loader.load_document("sample.txt")

    assert result["doc_id"] == "engineering_rag_guide"
    assert result["title"] == "RAG Engineering Guide"
    assert result["file_name"] == "sample.txt"
    assert result["file_type"] == "txt"
    assert result["department"] == "engineering"
    assert "RAG retrieves relevant document information." in result["content"]


def test_load_markdown_document(raw_data_dir):
    file_path = raw_data_dir / "sample.md"
    file_path.write_text(
        "# Engineering Handbook\n\n"
        "## Deployment Policy\n\n"
        "Approval is required.",
        encoding="utf-8",
    )

    register_document(raw_data_dir, "sample.md")

    result = document_loader.load_document("sample.md")

    assert result["file_type"] == "md"
    assert "# Engineering Handbook" in result["content"]
    assert "## Deployment Policy" in result["content"]


def test_load_docx_document(raw_data_dir):
    file_path = raw_data_dir / "sample.docx"
    create_docx(file_path)

    register_document(raw_data_dir, "sample.docx")

    result = document_loader.load_document("sample.docx")

    assert result["file_type"] == "docx"
    assert "Employee Policy" in result["content"]
    assert "20 annual leave days" in result["content"]
    assert "Engineering | 20" in result["content"]


def test_load_pdf_document(raw_data_dir):
    file_path = raw_data_dir / "sample.pdf"
    create_pdf(file_path)

    register_document(raw_data_dir, "sample.pdf")

    result = document_loader.load_document("sample.pdf")

    assert result["file_type"] == "pdf"
    assert "[Page 1]" in result["content"]
    assert "Company Finance Report" in result["content"]
    assert "50 million rupees" in result["content"]


# --------------------------------------------------
# DOCUMENT METADATA TESTS
# --------------------------------------------------

def test_document_id_is_stable_across_loads(raw_data_dir):
    file_path = raw_data_dir / "sample.txt"
    file_path.write_text("Test document.", encoding="utf-8")

    register_document(
        raw_data_dir,
        "sample.txt",
        doc_id="stable_test_document",
    )

    first_result = document_loader.load_document("sample.txt")
    second_result = document_loader.load_document("sample.txt")

    assert first_result["doc_id"] == "stable_test_document"
    assert second_result["doc_id"] == "stable_test_document"


def test_document_access_metadata_is_loaded(raw_data_dir):
    file_path = raw_data_dir / "finance.txt"
    file_path.write_text("Confidential finance information.", encoding="utf-8")

    register_document(
        raw_data_dir,
        "finance.txt",
        doc_id="finance_report",
        title="Finance Report",
        department="finance",
        sensitivity="restricted",
        allowed_roles=["finance_manager", "executive"],
    )

    result = document_loader.load_document("finance.txt")

    assert result["doc_id"] == "finance_report"
    assert result["title"] == "Finance Report"
    assert result["department"] == "finance"
    assert result["sensitivity"] == "restricted"
    assert result["allowed_roles"] == ["executive", "finance_manager"]


def test_source_path_is_project_relative(raw_data_dir):
    file_path = raw_data_dir / "sample.txt"
    file_path.write_text("Test document.", encoding="utf-8")

    register_document(raw_data_dir, "sample.txt")

    result = document_loader.load_document("sample.txt")

    assert result["source_path"] == "data/raw/sample.txt"


# --------------------------------------------------
# SECURITY AND VALIDATION TESTS
# --------------------------------------------------

def test_reject_unregistered_document(raw_data_dir):
    file_path = raw_data_dir / "unregistered.txt"
    file_path.write_text("Unregistered document.", encoding="utf-8")

    with pytest.raises(PermissionError, match="not registered"):
        document_loader.load_document("unregistered.txt")


def test_reject_invalid_access_rules(raw_data_dir):
    file_path = raw_data_dir / "invalid.txt"
    file_path.write_text("Invalid access document.", encoding="utf-8")

    register_document(
        raw_data_dir,
        "invalid.txt",
        sensitivity="restricted",
        allowed_roles=["intern"],
    )

    with pytest.raises(
        document_loader.DocumentLoadError,
        match="Invalid access rules",
    ):
        document_loader.load_document("invalid.txt")


def test_reject_duplicate_document_ids(raw_data_dir):
    file_path = raw_data_dir / "sample.txt"
    file_path.write_text("Test document.", encoding="utf-8")

    register_document(
        raw_data_dir,
        "sample.txt",
        doc_id="duplicate_id",
    )

    register_document(
        raw_data_dir,
        "another.txt",
        doc_id="duplicate_id",
    )

    with pytest.raises(
        document_loader.DocumentLoadError,
        match="Duplicate document ID",
    ):
        document_loader.load_document("sample.txt")


def test_reject_document_outside_raw_directory(raw_data_dir, tmp_path):
    outside_file = tmp_path / "outside.txt"
    outside_file.write_text("Outside document.", encoding="utf-8")

    with pytest.raises(PermissionError, match="Access denied"):
        document_loader.load_document(outside_file)


def test_reject_unsupported_file_format(raw_data_dir):
    file_path = raw_data_dir / "sample.csv"
    file_path.write_text(
        "name,value\nexample,123",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="Unsupported file format"):
        document_loader.load_document("sample.csv")


def test_missing_document_raises_file_not_found(raw_data_dir):
    with pytest.raises(FileNotFoundError, match="Document not found"):
        document_loader.load_document("missing.txt")
