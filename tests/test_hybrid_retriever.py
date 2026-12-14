
import pytest

from app.retrieval.hybrid_retriever import (
    HybridRetriever,
    HybridRetrieverError,
)
from app.retrieval.bm25_retriever import BM25Retriever
from app.retrieval.vector_store import VectorStore


class FakeVectorStore:
    """Fake semantic retriever for isolated hybrid tests."""

    def __init__(self, results=None, error=None):
        self.results = results or []
        self.error = error
        self.calls = []

    def search(self, query, user_role, top_k=5):
        self.calls.append((query, user_role, top_k))

        if self.error:
            raise self.error

        return self.results[:top_k]


class FakeBM25Retriever:
    """Fake keyword retriever for isolated hybrid tests."""

    def __init__(self, results=None, error=None):
        self.results = results or []
        self.error = error
        self.calls = []

    def search(self, query, user_role, top_k=5):
        self.calls.append((query, user_role, top_k))

        if self.error:
            raise self.error

        return self.results[:top_k]


def make_result(
    chunk_id,
    content="Example company document content.",
    score=None,
    similarity_score=None,
):
    result = {
        "chunk_id": chunk_id,
        "content": content,
        "metadata": {
            "doc_id": "company_doc",
            "department": "engineering",
        },
    }

    if score is not None:
        result["score"] = score

    if similarity_score is not None:
        result["similarity_score"] = similarity_score

    return result


@pytest.fixture
def semantic_results():
    return [
        make_result(
            "chunk_001",
            "Python backend engineering.",
            similarity_score=0.95,
        ),
        make_result(
            "chunk_002",
            "Distributed system architecture.",
            similarity_score=0.88,
        ),
        make_result(
            "chunk_003",
            "Database transaction management.",
            similarity_score=0.75,
        ),
    ]


@pytest.fixture
def keyword_results():
    return [
        make_result(
            "chunk_002",
            "Distributed system architecture.",
            score=4.5,
        ),
        make_result(
            "chunk_001",
            "Python backend engineering.",
            score=3.8,
        ),
        make_result(
            "chunk_004",
            "REST API implementation.",
            score=2.1,
        ),
    ]


@pytest.fixture
def hybrid(semantic_results, keyword_results):
    return HybridRetriever(
        vector_store=FakeVectorStore(semantic_results),
        bm25_retriever=FakeBM25Retriever(keyword_results),
    )


def test_constructor_accepts_valid_retrievers():
    hybrid = HybridRetriever(
        FakeVectorStore(),
        FakeBM25Retriever(),
    )

    assert isinstance(hybrid, HybridRetriever)


@pytest.mark.parametrize(
    "vector_store,bm25_retriever",
    [
        (None, FakeBM25Retriever()),
        (FakeVectorStore(), None),
        (object(), FakeBM25Retriever()),
        (FakeVectorStore(), object()),
    ],
)
def test_constructor_rejects_invalid_retrievers(
    vector_store,
    bm25_retriever,
):
    with pytest.raises(HybridRetrieverError):
        HybridRetriever(vector_store, bm25_retriever)


def test_rrf_calculates_score_for_document_in_both_lists():
    semantic = [make_result("chunk_001", similarity_score=0.9)]
    keyword = [make_result("chunk_001", score=5.0)]

    results = HybridRetriever.reciprocal_rank_fusion(
        semantic,
        keyword,
    )

    expected_score = (1 / 61) + (1 / 61)

    assert len(results) == 1
    assert results[0]["chunk_id"] == "chunk_001"
    assert results[0]["rrf_score"] == pytest.approx(expected_score)


def test_rrf_calculates_score_for_document_in_one_list_only():
    semantic = [make_result("chunk_001", similarity_score=0.9)]
    keyword = []

    results = HybridRetriever.reciprocal_rank_fusion(
        semantic,
        keyword,
    )

    assert len(results) == 1
    assert results[0]["rrf_score"] == pytest.approx(1 / 61)
    assert results[0]["semantic_rank"] == 1
    assert results[0]["keyword_rank"] is None


def test_rrf_combines_rankings_and_merges_duplicates(
    semantic_results,
    keyword_results,
):
    results = HybridRetriever.reciprocal_rank_fusion(
        semantic_results,
        keyword_results,
    )

    ids = [result["chunk_id"] for result in results]

    assert len(ids) == 4
    assert len(ids) == len(set(ids))

    assert ids[0] == "chunk_001"
    assert ids[1] == "chunk_002"


def test_rrf_preserves_original_retrieval_scores(hybrid):
    results = hybrid.search(
        query="Python backend",
        user_role="employee",
    )

    chunk = next(
        result
        for result in results
        if result["chunk_id"] == "chunk_001"
    )

    assert chunk["semantic_score"] == 0.95
    assert chunk["keyword_score"] == 3.8
    assert chunk["semantic_rank"] == 1
    assert chunk["keyword_rank"] == 2


def test_rrf_preserves_metadata(hybrid):
    results = hybrid.search(
        query="Python backend",
        user_role="employee",
    )

    assert results[0]["metadata"]["doc_id"] == "company_doc"
    assert results[0]["metadata"]["department"] == "engineering"


def test_rrf_respects_top_k(hybrid):
    results = hybrid.search(
        query="Python backend",
        user_role="employee",
        top_k=2,
    )

    assert len(results) == 2


def test_hybrid_uses_same_role_for_both_retrievers(hybrid):
    hybrid.search(
        query="Python backend",
        user_role="employee",
    )

    assert hybrid.vector_store.calls[0][1] == "employee"
    assert hybrid.bm25_retriever.calls[0][1] == "employee"


def test_hybrid_requests_at_least_five_candidates(hybrid):
    hybrid.search(
        query="Python backend",
        user_role="employee",
        top_k=2,
    )

    assert hybrid.vector_store.calls[0][2] == 5
    assert hybrid.bm25_retriever.calls[0][2] == 5


def test_semantic_only_results_are_preserved():
    hybrid = HybridRetriever(
        FakeVectorStore([
            make_result("semantic_only", similarity_score=0.9)
        ]),
        FakeBM25Retriever(),
    )

    results = hybrid.search("Python", "employee")

    assert len(results) == 1
    assert results[0]["chunk_id"] == "semantic_only"


def test_keyword_only_results_are_preserved():
    hybrid = HybridRetriever(
        FakeVectorStore(),
        FakeBM25Retriever([
            make_result("keyword_only", score=3.5)
        ]),
    )

    results = hybrid.search("Python", "employee")

    assert len(results) == 1
    assert results[0]["chunk_id"] == "keyword_only"


def test_empty_results_return_empty_list():
    hybrid = HybridRetriever(
        FakeVectorStore(),
        FakeBM25Retriever(),
    )

    assert hybrid.search("Python", "employee") == []


def test_invalid_query_is_rejected():
    hybrid = HybridRetriever(
        FakeVectorStore(),
        FakeBM25Retriever(),
    )

    with pytest.raises(HybridRetrieverError):
        hybrid.search("", "employee")


def test_invalid_role_is_rejected():
    hybrid = HybridRetriever(
        FakeVectorStore(),
        FakeBM25Retriever(),
    )

    with pytest.raises(HybridRetrieverError):
        hybrid.search("Python", "")


@pytest.mark.parametrize("top_k", [0, -1, True, 1.5])
def test_invalid_top_k_is_rejected(top_k):
    hybrid = HybridRetriever(
        FakeVectorStore(),
        FakeBM25Retriever(),
    )

    with pytest.raises(HybridRetrieverError):
        hybrid.search("Python", "employee", top_k=top_k)


def test_duplicate_ids_within_semantic_results_are_rejected():
    semantic = [
        make_result("chunk_001"),
        make_result("chunk_001"),
    ]

    with pytest.raises(HybridRetrieverError):
        HybridRetriever.reciprocal_rank_fusion(semantic, [])


def test_duplicate_ids_within_keyword_results_are_rejected():
    keyword = [
        make_result("chunk_001"),
        make_result("chunk_001"),
    ]

    with pytest.raises(HybridRetrieverError):
        HybridRetriever.reciprocal_rank_fusion([], keyword)


def test_invalid_rrf_constant_is_rejected():
    with pytest.raises(HybridRetrieverError):
        HybridRetriever.reciprocal_rank_fusion(
            [],
            [],
            rrf_constant=-1,
        )


def test_unauthorized_results_are_not_returned():
    # Both real retrievers are tested independently elsewhere.
    # This integration-style test verifies that the hybrid layer
    # does not invent or reintroduce chunks absent from their outputs.
    hybrid = HybridRetriever(
        FakeVectorStore([
            make_result("authorized_chunk")
        ]),
        FakeBM25Retriever([]),
    )

    results = hybrid.search("Python", "intern")

    assert [
        result["chunk_id"] for result in results
    ] == ["authorized_chunk"]


def test_vector_retrieval_failure_is_wrapped():
    from app.retrieval.vector_store import VectorStoreError

    hybrid = HybridRetriever(
        FakeVectorStore(error=VectorStoreError("vector failure")),
        FakeBM25Retriever(),
    )

    with pytest.raises(HybridRetrieverError):
        hybrid.search("Python", "employee")


def test_bm25_retrieval_failure_is_wrapped():
    from app.retrieval.bm25_retriever import BM25RetrieverError

    hybrid = HybridRetriever(
        FakeVectorStore(),
        FakeBM25Retriever(
            error=BM25RetrieverError("BM25 failure")
        ),
    )

    with pytest.raises(HybridRetrieverError):
        hybrid.search("Python", "employee")
