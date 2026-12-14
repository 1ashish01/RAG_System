
from pathlib import Path

import pytest

from app.retrieval.vector_store import VectorStore, VectorStoreError


@pytest.fixture
def vector_store(tmp_path):
    """Create an isolated persistent ChromaDB instance."""
    database_path = tmp_path / "chroma_test"

    store = VectorStore(persist_directory=database_path)

    yield store

    store.client.close()


def make_chunk(
    chunk_id,
    content,
    sensitivity="internal",
    allowed_roles=None,
    department="engineering",
):
    """Build a valid chunk using the project's metadata schema."""

    if allowed_roles is None:
        allowed_roles = [
            "employee",
            "hr",
            "engineer",
            "finance_manager",
            "executive",
        ]

    return {
        "chunk_id": chunk_id,
        "doc_id": f"doc_{chunk_id}",
        "title": f"Document {chunk_id}",
        "department": department,
        "file_name": f"{chunk_id}.md",
        "file_type": "md",
        "source_path": f"data/raw/{chunk_id}.md",
        "sensitivity": sensitivity,
        "allowed_roles": allowed_roles,
        "heading_path": "Company Information",
        "section_title": "Company Information",
        "content_type": "paragraph",
        "chunk_index": 0,
        "page_numbers": [],
        "content": content,
    }


def test_add_chunks_stores_documents(vector_store):
    chunks = [
        make_chunk(
            "engineering_001",
            "The engineering team uses Python and Django.",
        ),
        make_chunk(
            "engineering_002",
            "The backend services use PostgreSQL.",
        ),
    ]

    inserted = vector_store.add_chunks(chunks)

    assert inserted == 2
    assert vector_store.count() == 2


def test_empty_chunk_list_returns_zero(vector_store):
    assert vector_store.add_chunks([]) == 0
    assert vector_store.count() == 0


def test_duplicate_chunk_ids_are_rejected(vector_store):
    chunk = make_chunk(
        "duplicate_001",
        "Example document content.",
    )

    with pytest.raises(VectorStoreError, match="Duplicate chunk ID"):
        vector_store.add_chunks([chunk, chunk])

    assert vector_store.count() == 0


def test_intern_can_retrieve_authorized_public_content(vector_store):
    chunks = [
        make_chunk(
            "public_001",
            "The company office is located in Mumbai.",
            sensitivity="public",
            allowed_roles=[
                "intern",
                "employee",
                "hr",
                "engineer",
                "finance_manager",
                "executive",
            ],
        )
    ]

    vector_store.add_chunks(chunks)

    results = vector_store.search(
        query="Where is the company office?",
        user_role="intern",
        top_k=5,
    )

    assert len(results) == 1
    assert results[0]["chunk_id"] == "public_001"


def test_intern_cannot_retrieve_restricted_finance_content(vector_store):
    chunks = [
        make_chunk(
            "finance_restricted_001",
            "The confidential Q3 revenue was 500 crore rupees.",
            sensitivity="restricted",
            allowed_roles=[
                "finance_manager",
                "executive",
            ],
            department="finance",
        )
    ]

    vector_store.add_chunks(chunks)

    results = vector_store.search(
        query="What was the Q3 revenue?",
        user_role="intern",
        top_k=5,
    )

    assert results == []

    # Verify that restricted content was not returned to the caller.
    assert all(
        "500 crore" not in result["content"]
        for result in results
    )


def test_finance_manager_can_retrieve_authorized_restricted_content(
    vector_store,
):
    chunks = [
        make_chunk(
            "finance_restricted_002",
            "The confidential Q3 revenue was 500 crore rupees.",
            sensitivity="restricted",
            allowed_roles=[
                "finance_manager",
                "executive",
            ],
            department="finance",
        )
    ]

    vector_store.add_chunks(chunks)

    results = vector_store.search(
        query="What was the Q3 revenue?",
        user_role="finance_manager",
        top_k=5,
    )

    assert len(results) == 1
    assert results[0]["chunk_id"] == "finance_restricted_002"
    assert "500 crore" in results[0]["content"]


def test_employee_cannot_retrieve_confidential_content(vector_store):
    chunks = [
        make_chunk(
            "hr_confidential_001",
            "Confidential employee salary information.",
            sensitivity="confidential",
            allowed_roles=["hr"],
            department="hr",
        )
    ]

    vector_store.add_chunks(chunks)

    results = vector_store.search(
        query="employee salary information",
        user_role="employee",
    )

    assert results == []


def test_invalid_user_role_is_rejected(vector_store):
    with pytest.raises(VectorStoreError):
        vector_store.search(
            query="company information",
            user_role="unknown_role",
        )


@pytest.mark.parametrize(
    "query,top_k",
    [
        ("", 5),
        ("   ", 5),
        ("company information", 0),
        ("company information", -1),
        ("company information", True),
    ],
)
def test_invalid_search_arguments_are_rejected(
    vector_store,
    query,
    top_k,
):
    with pytest.raises(VectorStoreError):
        vector_store.search(
            query=query,
            user_role="employee",
            top_k=top_k,
        )


def test_invalid_access_rules_are_rejected(vector_store):
    chunk = make_chunk(
        "invalid_access_001",
        "Invalid access metadata.",
        sensitivity="restricted",
        allowed_roles=["intern"],
    )

    with pytest.raises(VectorStoreError, match="Invalid access rules"):
        vector_store.add_chunks([chunk])

    assert vector_store.count() == 0


def test_chunks_persist_after_reopening_database(tmp_path):
    database_path = Path(tmp_path) / "persistent_chroma"

    first_store = VectorStore(
        persist_directory=database_path,
    )

    first_store.add_chunks(
        [
            make_chunk(
                "persistent_001",
                "The backend uses Python and PostgreSQL.",
            )
        ]
    )

    assert first_store.count() == 1

    first_store.client.close()

    second_store = VectorStore(
        persist_directory=database_path,
    )

    results = second_store.search(
        query="Which technologies are used by the backend?",
        user_role="employee",
    )

    assert second_store.count() == 1
    assert len(results) == 1
    assert results[0]["chunk_id"] == "persistent_001"

    second_store.client.close()


def test_source_and_page_metadata_are_preserved(vector_store):
    chunk = make_chunk(
        "citation_001",
        "The engineering team maintains the backend platform.",
    )

    chunk["page_numbers"] = [2, 3]

    vector_store.add_chunks([chunk])

    results = vector_store.search(
        query="Who maintains the backend platform?",
        user_role="employee",
    )

    assert len(results) == 1

    metadata = results[0]["metadata"]

    assert metadata["doc_id"] == "doc_citation_001"
    assert metadata["file_name"] == "citation_001.md"
    assert metadata["source_path"] == "data/raw/citation_001.md"
    assert metadata["page_numbers"] == "2,3"

def test_reset_clears_existing_chunks_and_allows_reindexing(vector_store):
    original_chunk = make_chunk(
        "original_001",
        "Original engineering document content.",
    )

    vector_store.add_chunks([original_chunk])
    assert vector_store.count() == 1

    vector_store.reset()

    assert vector_store.count() == 0

    replacement_chunk = make_chunk(
        "replacement_001",
        "Replacement engineering document content.",
    )

    inserted = vector_store.add_chunks([replacement_chunk])

    assert inserted == 1
    assert vector_store.count() == 1

def test_get_all_chunks_restores_stored_chunk_metadata(vector_store):
    chunk = make_chunk(
        "restore_001",
        "The engineering team uses Python.",
    )
    chunk["page_numbers"] = [2, 3]

    vector_store.add_chunks([chunk])

    restored = vector_store.get_all_chunks()

    assert len(restored) == 1
    assert restored[0]["chunk_id"] == "restore_001"
    assert restored[0]["content"] == chunk["content"]
    assert set(restored[0]["allowed_roles"]) == set(chunk["allowed_roles"])
    assert restored[0]["page_numbers"] == [2, 3]
    assert restored[0]["doc_id"] == chunk["doc_id"]


def test_get_all_chunks_preserves_empty_access_permissions(vector_store):
    chunk = make_chunk(
        "no_access_001",
        "This document must not be accessible.",
        sensitivity="restricted",
        allowed_roles=[],
    )

    vector_store.add_chunks([chunk])

    restored = vector_store.get_all_chunks()

    assert len(restored) == 1
    assert restored[0]["allowed_roles"] == []


@pytest.mark.parametrize(
    "page_numbers",
    [
        [True],
        [1.5],
        ["2"],
        [0],
        [-1],
    ],
)
def test_invalid_page_numbers_are_rejected(vector_store, page_numbers):
    chunk = make_chunk(
        "invalid_pages_001",
        "Example content with invalid page metadata.",
    )
    chunk["page_numbers"] = page_numbers

    with pytest.raises(VectorStoreError, match="page_numbers"):
        vector_store.add_chunks([chunk])

    assert vector_store.count() == 0

@pytest.mark.parametrize(
    "field,value",
    [
        ("doc_id", ""),
        ("doc_id", 123),
        ("title", ""),
        ("title", None),
        ("department", 123),
        ("file_name", ""),
        ("file_type", None),
        ("source_path", 123),
        ("heading_path", None),
        ("section_title", ""),
        ("content_type", 123),
    ],
)
def test_invalid_metadata_fields_are_rejected(
    vector_store,
    field,
    value,
):
    chunk = make_chunk(
        "invalid_metadata_001",
        "Example content.",
    )
    chunk[field] = value

    with pytest.raises(VectorStoreError):
        vector_store.add_chunks([chunk])

    assert vector_store.count() == 0

@pytest.mark.parametrize(
    "sensitivity,allowed_roles",
    [
        ("internal", "employee"),
        ("internal", [None]),
        ("internal", ["unknown_role"]),
        ("internal", ["   "]),
        ("restricted", ["intern"]),
    ],
)
def test_invalid_allowed_roles_are_rejected(
    vector_store,
    sensitivity,
    allowed_roles,
):
    chunk = make_chunk(
        "invalid_roles_001",
        "Example content with invalid access rules.",
        sensitivity=sensitivity,
        allowed_roles=allowed_roles,
    )

    with pytest.raises(VectorStoreError):

        vector_store.add_chunks([chunk])

    assert vector_store.count() == 0

def test_search_rejects_inconsistent_result_array_lengths(vector_store):
    class FakeCollection:
        def count(self):
            return 1

        def query(self, **kwargs):
            return {
                "ids": [["chunk_001", "chunk_002"]],
                "documents": [["Content 1", "Content 2"]],
                "metadatas": [{"doc_id": "doc_001"}],
                "distances": [[0.1, 0.2]],
            }

    vector_store.collection = FakeCollection()

    with pytest.raises(
        VectorStoreError,
        match="inconsistent result arrays",
    ):
        vector_store.search(
            query="example query",
            user_role="employee",
        )
def test_search_rejects_inconsistent_result_array_lengths(vector_store):
    class FakeCollection:
        def count(self):
            return 1

        def query(self, **kwargs):
            return {
                "ids": [["chunk_001", "chunk_002"]],
                "documents": [["Content 1", "Content 2"]],
                "metadatas": [[{"doc_id": "doc_001"}]],
                "distances": [[0.1, 0.2]],
            }

def test_get_all_chunks_rejects_invalid_chunk_ids(vector_store):
    class FakeCollection:
        def count(self):
            return 1

        def get(self, **kwargs):
            return {
                "ids": [""],
                "documents": ["Valid content"],
                "metadatas": [
                    {
                        "doc_id": "doc_001",
                        "page_numbers": "1",
                        "allowed_roles": ["employee"],
                    }
                ],
            }

    vector_store.collection = FakeCollection()

    with pytest.raises(VectorStoreError):
        vector_store.get_all_chunks()

@pytest.mark.parametrize(
    "content",
    [
        "",
        "   ",
        None,
        123,
    ],
)
def test_get_all_chunks_rejects_invalid_content(
    vector_store,
    content,
):
    class FakeCollection:
        def count(self):
            return 1

        def get(self, **kwargs):
            return {
                "ids": ["chunk_001"],
                "documents": [content],
                "metadatas": [
                    {
                        "doc_id": "doc_001",
                        "page_numbers": "1",
                        "allowed_roles": ["employee"],
                    }
                ],
            }

    vector_store.collection = FakeCollection()

    with pytest.raises(VectorStoreError):
        vector_store.get_all_chunks()

def test_get_all_chunks_rejects_missing_required_metadata(vector_store):
    class FakeCollection:
        def count(self):
            return 1

        def get(self, **kwargs):
            return {
                "ids": ["chunk_001"],
                "documents": ["Valid content"],
                "metadatas": [
                    {
                        "title": "Test Document",
                        "page_numbers": "1",
                        "allowed_roles": ["employee"],
                    }
                ],
            }

    vector_store.collection = FakeCollection()

    with pytest.raises(VectorStoreError):
        vector_store.get_all_chunks()

def test_get_all_chunks_rejects_malformed_stored_page_numbers(vector_store):
    chunk = make_chunk(
        "malformed_pages_001",
        "Example content with malformed stored page metadata.",
    )

    class FakeCollection:
        def count(self):
            return 1

        def get(self, **kwargs):
            metadata = vector_store._build_metadata(chunk)
            metadata["page_numbers"] = "1,invalid"

            return {
                "ids": ["malformed_pages_001"],
                "documents": [chunk["content"]],
                "metadatas": [metadata],
            }

    vector_store.collection = FakeCollection()

    with pytest.raises(VectorStoreError, match="page numbers"):
        vector_store.get_all_chunks()

@pytest.mark.parametrize(
    "stored_page_numbers",
    ["1,,2", "1,", ",2", " , "],
)
def test_get_all_chunks_rejects_empty_stored_page_number_segments(
    vector_store,
    stored_page_numbers,
):
    chunk = make_chunk(
        "empty_page_segment_001",
        "Example content with malformed page metadata.",
    )

    class FakeCollection:
        def count(self):
            return 1

        def get(self, **kwargs):
            metadata = vector_store._build_metadata(chunk)
            metadata["page_numbers"] = stored_page_numbers

            return {
                "ids": ["empty_page_segment_001"],
                "documents": [chunk["content"]],
                "metadatas": [metadata],
            }

    vector_store.collection = FakeCollection()

    with pytest.raises(VectorStoreError, match="page numbers"):
        vector_store.get_all_chunks()