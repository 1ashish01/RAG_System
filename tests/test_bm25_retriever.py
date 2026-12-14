
import pytest

import re
from typing import Any, Sequence

from app.retrieval.bm25_retriever import (
    BM25Retriever,
    BM25RetrieverError,
)


@pytest.fixture
def retriever():
    return BM25Retriever()


def make_chunk(
    chunk_id,
    content,
    sensitivity="internal",
    allowed_roles=None,
    department="engineering",
):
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
        "content": content,
    }


def test_add_chunks_to_index(retriever):
    chunks = [
        make_chunk(
            "engineering_001",
            "Python Django backend development.",
        ),
        make_chunk(
            "engineering_002",
            "PostgreSQL database management.",
        ),
    ]

    inserted = retriever.add_chunks(chunks)

    assert inserted == 2
    assert retriever.count() == 2


def test_empty_chunk_list_returns_zero(retriever):
    assert retriever.add_chunks([]) == 0
    assert retriever.count() == 0


def test_tokenization_normalizes_text(retriever):
    tokens = retriever.tokenize(
        "Python, DJANGO 6.0 and PostgreSQL!"
    )

    assert tokens == [
        "python",
        "django",
        "6",
        "0",
        "and",
        "postgresql",
    ]


def test_search_returns_relevant_keyword_results(retriever):
    retriever.add_chunks(
        [
            make_chunk(
                "python_001",
                "Python Django backend development.",
            ),
            make_chunk(
                "database_001",
                "PostgreSQL database administration.",
            ),
            make_chunk(
                "hr_001",
                "Employee leave and attendance policies.",
                department="hr",
            ),
        ]
    )

    results = retriever.search(
        query="Python Django backend",
        user_role="employee",
        top_k=5,
    )

    assert len(results) >= 1
    assert results[0]["chunk_id"] == "python_001"
    assert results[0]["score"] > 0


def test_search_respects_top_k(retriever):
    retriever.add_chunks(
        [
            make_chunk(
                f"python_{index}",
                f"Python backend development service number {index}.",
            )
            for index in range(5)
        ]
    )

    results = retriever.search(
        query="Python backend development",
        user_role="employee",
        top_k=2,
    )

    assert len(results) == 2


def test_intern_cannot_retrieve_restricted_finance_content(retriever):
    retriever.add_chunks(
        [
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
    )

    results = retriever.search(
        query="What was the Q3 revenue?",
        user_role="intern",
    )

    assert results == []


def test_finance_manager_can_retrieve_restricted_content(retriever):
    retriever.add_chunks(
        [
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
    )

    results = retriever.search(
        query="Q3 revenue",
        user_role="finance_manager",
    )

    assert len(results) == 1
    assert results[0]["chunk_id"] == "finance_restricted_002"
    assert "500 crore" in results[0]["content"]


def test_unauthorized_documents_do_not_influence_ranking(retriever):
    retriever.add_chunks(
        [
            make_chunk(
                "authorized_001",
                "Python backend engineering services.",
            ),
            make_chunk(
                "restricted_001",
                "Python Python Python Python Python confidential finance data.",
                sensitivity="restricted",
                allowed_roles=[
                    "finance_manager",
                    "executive",
                ],
                department="finance",
            ),
        ]
    )

    results = retriever.search(
        query="Python",
        user_role="employee",
    )

    assert len(results) == 1
    assert results[0]["chunk_id"] == "authorized_001"
    assert "confidential finance" not in results[0]["content"]


def test_employee_cannot_retrieve_confidential_hr_content(retriever):
    retriever.add_chunks(
        [
            make_chunk(
                "hr_confidential_001",
                "Confidential employee salary information.",
                sensitivity="confidential",
                allowed_roles=["hr"],
                department="hr",
            )
        ]
    )

    results = retriever.search(
        query="employee salary information",
        user_role="employee",
    )

    assert results == []


def test_invalid_access_rules_are_rejected(retriever):
    chunk = make_chunk(
        "invalid_001",
        "Invalid access metadata.",
        sensitivity="restricted",
        allowed_roles=["intern"],
    )

    with pytest.raises(
        BM25RetrieverError,
        match="Invalid access rules",
    ):
        retriever.add_chunks([chunk])

    assert retriever.count() == 0


def test_missing_access_metadata_is_rejected(retriever):
    chunk = make_chunk(
        "missing_access_001",
        "Example document.",
    )

    del chunk["allowed_roles"]

    with pytest.raises(BM25RetrieverError):
        retriever.add_chunks([chunk])

    assert retriever.count() == 0


def test_duplicate_chunk_ids_are_rejected(retriever):
    chunk = make_chunk(
        "duplicate_001",
        "Python backend development.",
    )

    with pytest.raises(
        BM25RetrieverError,
        match="Duplicate chunk ID",
    ):
        retriever.add_chunks([chunk, chunk])

    assert retriever.count() == 0


def test_existing_chunk_can_be_updated(retriever):
    original = make_chunk(
        "update_001",
        "Python backend development.",
    )

    updated = make_chunk(
        "update_001",
        "Java microservice development.",
    )

    retriever.add_chunks([original])

    inserted = retriever.add_chunks([updated])

    assert inserted == 1
    assert retriever.count() == 1

    results = retriever.search(
        query="Java microservice",
        user_role="employee",
    )

    assert len(results) == 1
    assert results[0]["chunk_id"] == "update_001"
    assert "Java" in results[0]["content"]


def test_empty_index_returns_no_results(retriever):
    results = retriever.search(
        query="Python backend",
        user_role="employee",
    )

    assert results == []


@pytest.mark.parametrize(
    "query,user_role,top_k",
    [
        ("", "employee", 5),
        ("   ", "employee", 5),
        ("!!!", "employee", 5),
        ("Python", "", 5),
        ("Python", "employee", 0),
        ("Python", "employee", -1),
        ("Python", "employee", True),
    ],
)
def test_invalid_search_arguments_are_rejected(
    retriever,
    query,
    user_role,
    top_k,
):
    with pytest.raises(BM25RetrieverError):
        retriever.search(
            query=query,
            user_role=user_role,
            top_k=top_k,
        )


def test_search_returns_source_metadata(retriever):
    retriever.add_chunks(
        [
            make_chunk(
                "citation_001",
                "Python backend engineering services.",
            )
        ]
    )

    results = retriever.search(
        query="Python backend",
        user_role="employee",
    )

    assert len(results) == 1

    metadata = results[0]["metadata"]

    assert metadata["doc_id"] == "doc_citation_001"
    assert metadata["file_name"] == "citation_001.md"
    assert metadata["source_path"] == "data/raw/citation_001.md"
    assert metadata["department"] == "engineering"

def test_search_results_cannot_mutate_internal_access_permissions(
    retriever,
):
    retriever.add_chunks(
        [
            make_chunk(
                "restricted_mutation_001",
                "Confidential Q3 revenue information.",
                sensitivity="restricted",
                allowed_roles=[
                    "finance_manager",
                    "executive",
                ],
                department="finance",
            )
        ]
    )

    finance_results = retriever.search(
        query="Q3 revenue",
        user_role="finance_manager",
    )

    assert len(finance_results) == 1

    finance_results[0]["metadata"]["allowed_roles"].append(
        "intern"
    )

    intern_results = retriever.search(
        query="Q3 revenue",
        user_role="intern",
    )

    assert intern_results == []


def test_reset_clears_existing_chunks_and_allows_reindexing(retriever):
    original_chunk = make_chunk(
        "original_001",
        "UniqueOriginalKeyword engineering documentation.",
    )

    retriever.add_chunks([original_chunk])
    assert retriever.count() == 1

    original_results = retriever.search(
        query="UniqueOriginalKeyword",
        user_role="employee",
        top_k=5,
    )
    assert len(original_results) == 1

    retriever.reset()
    assert retriever.count() == 0

    cleared_results = retriever.search(
        query="UniqueOriginalKeyword",
        user_role="employee",
        top_k=5,
    )
    assert cleared_results == []

    replacement_chunk = make_chunk(
        "replacement_001",
        "ReplacementKeyword engineering documentation.",
    )

    inserted = retriever.add_chunks([replacement_chunk])
    assert inserted == 1
    assert retriever.count() == 1

    replacement_results = retriever.search(
        query="ReplacementKeyword",
        user_role="employee",
        top_k=5,
    )

    assert len(replacement_results) == 1
    assert replacement_results[0]["chunk_id"] == "replacement_001"