
import pytest

from app.chunking.structure_aware_chunker import (
    ChunkingError,
    chunk_document,
)


def make_document(blocks):
    return {
        "doc_id": "engineering_policy",
        "title": "Engineering Policy",
        "department": "engineering",
        "file_name": "engineering_policy.md",
        "file_type": "md",
        "source_path": "data/raw/engineering_policy.md",
        "sensitivity": "internal",
        "allowed_roles": ["employee", "engineer", "executive"],
        "blocks": blocks,
    }


def test_groups_content_by_heading_sections():
    document = make_document([
        {
            "content": "Overview",
            "content_type": "heading",
            "heading_path": ["Overview"],
        },
        {
            "content": "This is the overview section.",
            "content_type": "paragraph",
            "heading_path": ["Overview"],
        },
        {
            "content": "Access Control",
            "content_type": "heading",
            "heading_path": ["Overview", "Access Control"],
        },
        {
            "content": "Only authorized users may access documents.",
            "content_type": "paragraph",
            "heading_path": ["Overview", "Access Control"],
        },
    ])

    chunks = chunk_document(document)

    assert len(chunks) == 2
    assert chunks[0]["heading_path"] == "Overview"
    assert chunks[1]["heading_path"] == "Overview > Access Control"
    assert "overview section" in chunks[0]["content"]
    assert "authorized users" in chunks[1]["content"]


def test_keeps_small_related_paragraphs_together():
    document = make_document([
        {
            "content": "First paragraph.",
            "content_type": "paragraph",
            "heading_path": ["Introduction"],
        },
        {
            "content": "Second paragraph.",
            "content_type": "paragraph",
            "heading_path": ["Introduction"],
        },
    ])

    chunks = chunk_document(
        document,
        max_words=20,
        overlap_words=0,
    )

    assert len(chunks) == 1
    assert "First paragraph." in chunks[0]["content"]
    assert "Second paragraph." in chunks[0]["content"]


def test_splits_oversized_text_with_overlap():
    words = [f"word{i}" for i in range(25)]

    document = make_document([
        {
            "content": " ".join(words),
            "content_type": "paragraph",
            "heading_path": [],
        }
    ])

    chunks = chunk_document(
        document,
        max_words=10,
        overlap_words=2,
    )

    assert len(chunks) == 3

    first_words = chunks[0]["content"].split()
    second_words = chunks[1]["content"].split()

    assert first_words[-2:] == second_words[:2]


def test_splits_tables_at_row_boundaries_and_repeats_header():
    document = make_document([
        {
            "content": (
                "Department | Headcount\n"
                "Engineering | 20\n"
                "Finance | 10\n"
                "Human Resources | 5"
            ),
            "content_type": "table",
            "heading_path": ["Departments"],
            "rows": [
                ["Department", "Headcount"],
                ["Engineering", "20"],
                ["Finance", "10"],
                ["Human Resources", "5"],
            ],
        }
    ])

    chunks = chunk_document(
    document,
    max_words=5,
    overlap_words=0,
)

    assert len(chunks) == 3

    for chunk in chunks:
        assert "Department | Headcount" in chunk["content"]

    combined_content = "\n".join(
        chunk["content"] for chunk in chunks
    )

    assert "Engineering | 20" in combined_content
    assert "Finance | 10" in combined_content
    assert "Human Resources | 5" in combined_content


def test_propagates_source_and_access_metadata():
    document = make_document([
        {
            "content": "Internal engineering guidance.",
            "content_type": "paragraph",
            "heading_path": ["Guidance"],
            "page_number": 3,
        }
    ])

    chunks = chunk_document(document)

    assert len(chunks) == 1

    chunk = chunks[0]

    assert chunk["doc_id"] == document["doc_id"]
    assert chunk["title"] == document["title"]
    assert chunk["department"] == document["department"]
    assert chunk["source_path"] == document["source_path"]
    assert chunk["sensitivity"] == "internal"
    assert chunk["allowed_roles"] == document["allowed_roles"]
    assert chunk["page_numbers"] == [3]


def test_chunk_ids_are_deterministic():
    document = make_document([
        {
            "content": "A short test paragraph.",
            "content_type": "paragraph",
            "heading_path": ["Testing"],
        }
    ])

    first_run = chunk_document(document)
    second_run = chunk_document(document)

    assert [
        chunk["chunk_id"] for chunk in first_run
    ] == [
        chunk["chunk_id"] for chunk in second_run
    ]

    assert first_run[0]["chunk_id"] == "engineering_policy:00000"


def test_empty_document_blocks_return_no_chunks():
    document = make_document([])

    assert chunk_document(document) == []


def test_rejects_missing_access_metadata():
    document = make_document([
        {
            "content": "Some content.",
            "content_type": "paragraph",
            "heading_path": [],
        }
    ])

    del document["allowed_roles"]

    with pytest.raises(ChunkingError):
        chunk_document(document)


def test_rejects_invalid_chunk_size():
    document = make_document([])

    with pytest.raises(ValueError):
        chunk_document(document, max_words=0)

    with pytest.raises(ValueError):
        chunk_document(
            document,
            max_words=10,
            overlap_words=10,
        )
def test_rejects_missing_file_name():
    document = make_document([])
    del document["file_name"]

    with pytest.raises(ChunkingError, match="file_name"):
        chunk_document(document)


def test_rejects_empty_file_name():
    document = make_document([])
    document["file_name"] = "   "

    with pytest.raises(ChunkingError, match="file_name"):
        chunk_document(document)


def test_rejects_boolean_max_words():
    document = make_document([])

    with pytest.raises(ValueError, match="max_words"):
        chunk_document(document, max_words=True)


def test_rejects_boolean_overlap_words():
    document = make_document([])

    with pytest.raises(ValueError, match="overlap_words"):
        chunk_document(
            document,
            max_words=10,
            overlap_words=True,
        )