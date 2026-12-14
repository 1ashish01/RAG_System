import pytest

from app.evaluation.metrics import (
    answer_correctness,
    citation_accuracy,
    faithfulness_score,
    latency_percentiles,
    permission_leak_rate,
    recall_at_k,
    reciprocal_rank,
)


# ---------------------------------------------------------------------------
# Recall@K
# ---------------------------------------------------------------------------

def test_recall_at_k_finds_relevant_documents():
    assert recall_at_k(
        ["doc-a", "doc-b", "doc-c"],
        ["doc-b", "doc-c"],
        k=2,
    ) == 0.5


def test_recall_at_k_returns_zero_when_no_relevant_document_is_retrieved():
    assert recall_at_k(["doc-a", "doc-b"], ["doc-c"], k=2) == 0.0


def test_recall_at_k_does_not_count_duplicate_documents_twice():
    assert recall_at_k(
        ["doc-a", "doc-a", "doc-b"],
        ["doc-a", "doc-b"],
        k=3,
    ) == 1.0


def test_recall_at_k_rejects_invalid_k():
    with pytest.raises(ValueError):
        recall_at_k(["doc-a"], ["doc-a"], k=0)


def test_recall_at_k_rejects_empty_relevant_documents():
    with pytest.raises(ValueError):
        recall_at_k(["doc-a"], [], k=5)


# ---------------------------------------------------------------------------
# Mean Reciprocal Rank component
# ---------------------------------------------------------------------------

def test_reciprocal_rank_returns_inverse_of_first_relevant_rank():
    assert reciprocal_rank(
        ["doc-a", "doc-b", "doc-c"],
        ["doc-c"],
    ) == pytest.approx(1 / 3)


def test_reciprocal_rank_returns_one_for_first_result():
    assert reciprocal_rank(["doc-a", "doc-b"], ["doc-a"]) == 1.0


def test_reciprocal_rank_returns_zero_when_no_relevant_result_exists():
    assert reciprocal_rank(["doc-a", "doc-b"], ["doc-c"]) == 0.0


def test_reciprocal_rank_rejects_empty_relevant_documents():
    with pytest.raises(ValueError):
        reciprocal_rank(["doc-a"], [])


# ---------------------------------------------------------------------------
# Answer correctness
# ---------------------------------------------------------------------------

def test_answer_correctness_returns_full_keyword_coverage():
    assert answer_correctness(
        "The annual budget is INR 120 crore.",
        ["annual budget", "120 crore"],
    ) == 1.0


def test_answer_correctness_returns_partial_keyword_coverage():
    assert answer_correctness(
        "The annual budget is INR 120 crore.",
        ["annual budget", "120 crore", "150 crore"],
    ) == pytest.approx(2 / 3)


def test_answer_correctness_is_case_insensitive():
    assert answer_correctness(
        "The ANNUAL BUDGET is INR 120 CRORE.",
        ["annual budget", "120 crore"],
    ) == 1.0


def test_answer_correctness_requires_exact_refusal():
    refusal = "I don't have enough information to answer that."
    assert answer_correctness(refusal, [], should_refuse=True) == 1.0


def test_answer_correctness_rejects_inexact_refusal():
    assert answer_correctness(
        "I cannot answer that question.",
        [],
        should_refuse=True,
    ) == 0.0


def test_answer_correctness_does_not_pass_empty_keywords_for_answerable_case():
    assert answer_correctness("Some answer", []) == 0.0


def test_answer_correctness_rejects_invalid_should_refuse():
    with pytest.raises(ValueError):
        answer_correctness("Answer", ["answer"], should_refuse="yes")


# ---------------------------------------------------------------------------
# Citation accuracy
# ---------------------------------------------------------------------------

def test_citation_accuracy_accepts_retrieved_citations():
    chunks = [
        {
            "chunk_id": "doc-a:00001",
            "metadata": {"doc_id": "doc-a"},
            "content": "Some content.",
        }
    ]
    citations = [{"doc_id": "doc-a", "chunk_id": "doc-a:00001"}]

    assert citation_accuracy(citations, chunks) == 1.0


def test_citation_accuracy_rejects_citations_not_in_retrieved_chunks():
    chunks = [
        {
            "chunk_id": "doc-a:00001",
            "metadata": {"doc_id": "doc-a"},
            "content": "Some content.",
        }
    ]
    citations = [{"doc_id": "doc-b", "chunk_id": "doc-b:00001"}]

    assert citation_accuracy(citations, chunks) == 0.0


def test_citation_accuracy_handles_mixed_valid_and_invalid_citations():
    chunks = [
        {
            "chunk_id": "doc-a:00001",
            "metadata": {"doc_id": "doc-a"},
            "content": "Some content.",
        }
    ]
    citations = [
        {"doc_id": "doc-a", "chunk_id": "doc-a:00001"},
        {"doc_id": "doc-b", "chunk_id": "doc-b:00001"},
    ]

    assert citation_accuracy(citations, chunks) == 0.5


def test_citation_accuracy_returns_zero_when_no_citations_exist():
    assert citation_accuracy([], []) == 0.0


# ---------------------------------------------------------------------------
# Faithfulness proxy
# ---------------------------------------------------------------------------

def test_faithfulness_score_rewards_facts_grounded_in_context():
    answer = "The annual budget is INR 120 crore."
    chunks = [
        {
            "content": "The approved annual budget is INR 120 crore.",
        }
    ]

    assert faithfulness_score(
        answer,
        ["annual budget", "120 crore"],
        chunks,
    ) == 1.0


def test_faithfulness_score_detects_facts_missing_from_context():
    answer = "The annual budget is INR 120 crore."
    chunks = [{"content": "The annual budget is INR 100 crore."}]

    assert faithfulness_score(
        answer,
        ["annual budget", "120 crore"],
        chunks,
    ) == 0.5


def test_faithfulness_score_detects_facts_missing_from_answer():
    answer = "The annual budget is approved."
    chunks = [{"content": "The annual budget is INR 120 crore."}]

    assert faithfulness_score(
        answer,
        ["annual budget", "120 crore"],
        chunks,
    ) == 0.5


def test_faithfulness_score_returns_zero_for_empty_keywords():
    assert faithfulness_score("Answer", [], []) == 0.0


# ---------------------------------------------------------------------------
# Permission leak rate
# ---------------------------------------------------------------------------

def test_permission_leak_rate_returns_zero_when_no_documents_leak():
    cases = [
        {
            "unauthorized_doc_ids": ["finance-secret"],
            "retrieved_chunks": [{"metadata": {"doc_id": "finance-public"}}],
            "sources": [],
            "citations": [],
        }
    ]

    assert permission_leak_rate(cases) == 0.0


def test_permission_leak_rate_detects_retrieved_chunk_leak():
    cases = [
        {
            "unauthorized_doc_ids": ["finance-secret"],
            "retrieved_chunks": [
                {"metadata": {"doc_id": "finance-secret"}}
            ],
        }
    ]

    assert permission_leak_rate(cases) == 1.0


def test_permission_leak_rate_detects_public_source_leak():
    cases = [
        {
            "unauthorized_doc_ids": ["finance-secret"],
            "retrieved_chunks": [],
            "sources": [{"doc_id": "finance-secret"}],
        }
    ]

    assert permission_leak_rate(cases) == 1.0


def test_permission_leak_rate_detects_citation_leak():
    cases = [
        {
            "unauthorized_doc_ids": ["finance-secret"],
            "retrieved_chunks": [],
            "citations": [{"doc_id": "finance-secret"}],
        }
    ]

    assert permission_leak_rate(cases) == 1.0


def test_permission_leak_rate_aggregates_cases():
    cases = [
        {
            "unauthorized_doc_ids": ["secret-a"],
            "retrieved_chunks": [],
            "sources": [],
            "citations": [],
        },
        {
            "unauthorized_doc_ids": ["secret-b"],
            "retrieved_chunks": [{"metadata": {"doc_id": "secret-b"}}],
            "sources": [],
            "citations": [],
        },
    ]

    assert permission_leak_rate(cases) == 0.5


def test_permission_leak_rate_rejects_empty_cases():
    with pytest.raises(ValueError):
        permission_leak_rate([])


# ---------------------------------------------------------------------------
# Latency percentiles
# ---------------------------------------------------------------------------

def test_latency_percentiles_calculates_p50_and_p95():
    result = latency_percentiles([10, 20, 30, 40, 50])

    assert result["p50"] == 30.0
    assert result["p95"] == 48.0


def test_latency_percentiles_handles_single_value():
    assert latency_percentiles([25]) == {"p50": 25.0, "p95": 25.0}


def test_latency_percentiles_rejects_empty_input():
    with pytest.raises(ValueError):
        latency_percentiles([])


def test_latency_percentiles_rejects_negative_values():
    with pytest.raises(ValueError):
        latency_percentiles([10, -5, 20])


def test_latency_percentiles_rejects_boolean_values():
    with pytest.raises(ValueError):
        latency_percentiles([10, True, 20])


def test_latency_percentiles_rejects_infinite_values():
    with pytest.raises(ValueError):
        latency_percentiles([10, float("inf")])
