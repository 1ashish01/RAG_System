"""Deterministic evaluation metrics for the company-document RAG system."""

import math
from collections.abc import Mapping, Sequence
from typing import Any


def _validate_string_sequence(values: Sequence[str], name: str) -> list[str]:
    """Validate and normalize a sequence of non-empty strings."""
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise ValueError(f"{name} must be a sequence of strings.")

    normalized = []
    for value in values:
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{name} must contain only non-empty strings.")
        normalized.append(value.strip())

    return normalized


def _normalize_text(value: str) -> str:
    """Normalize text for case-insensitive phrase matching."""
    return " ".join(value.lower().split())


def recall_at_k(
    retrieved_doc_ids: Sequence[str],
    relevant_doc_ids: Sequence[str],
    k: int = 5,
) -> float:
    """Calculate document-level Recall@K."""
    if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
        raise ValueError("k must be a positive integer.")

    retrieved = _validate_string_sequence(
        retrieved_doc_ids, "retrieved_doc_ids"
    )
    relevant = set(
        _validate_string_sequence(relevant_doc_ids, "relevant_doc_ids")
    )

    if not relevant:
        raise ValueError("relevant_doc_ids cannot be empty.")

    retrieved_top_k = set(retrieved[:k])
    return len(retrieved_top_k.intersection(relevant)) / len(relevant)


def reciprocal_rank(
    retrieved_doc_ids: Sequence[str],
    relevant_doc_ids: Sequence[str],
) -> float:
    """Calculate reciprocal rank of the first relevant document."""
    retrieved = _validate_string_sequence(
        retrieved_doc_ids, "retrieved_doc_ids"
    )
    relevant = set(
        _validate_string_sequence(relevant_doc_ids, "relevant_doc_ids")
    )

    if not relevant:
        raise ValueError("relevant_doc_ids cannot be empty.")

    for rank, doc_id in enumerate(retrieved, start=1):
        if doc_id in relevant:
            return 1.0 / rank

    return 0.0


def answer_correctness(
    answer: str,
    expected_keywords: Sequence[str],
    should_refuse: bool = False,
) -> float:
    """Measure expected keyword coverage or exact refusal correctness."""
    if not isinstance(answer, str):
        raise ValueError("answer must be a string.")

    if not isinstance(should_refuse, bool):
        raise ValueError("should_refuse must be a boolean.")

    keywords = _validate_string_sequence(
        expected_keywords, "expected_keywords"
    )

    refusal = "I don't have enough information to answer that."

    if should_refuse:
        return float(answer.strip() == refusal)

    if not keywords:
        return 0.0

    normalized_answer = _normalize_text(answer)
    matched = sum(
        _normalize_text(keyword) in normalized_answer
        for keyword in keywords
    )

    return matched / len(keywords)


def citation_accuracy(
    citations: Sequence[Mapping[str, Any]],
    retrieved_chunks: Sequence[Mapping[str, Any]],
) -> float:
    """Measure the proportion of citations referencing retrieved chunks."""
    if isinstance(citations, (str, bytes)) or not isinstance(
        citations, Sequence
    ):
        raise ValueError("citations must be a sequence.")

    if isinstance(retrieved_chunks, (str, bytes)) or not isinstance(
        retrieved_chunks, Sequence
    ):
        raise ValueError("retrieved_chunks must be a sequence.")

    if not citations:
        return 0.0

    retrieved_pairs = set()

    for chunk in retrieved_chunks:
        if not isinstance(chunk, Mapping):
            raise ValueError("Each retrieved chunk must be a mapping.")

        metadata = chunk.get("metadata", {})
        if not isinstance(metadata, Mapping):
            raise ValueError("Chunk metadata must be a mapping.")

        doc_id = metadata.get("doc_id", chunk.get("doc_id"))
        chunk_id = chunk.get("chunk_id")

        if isinstance(doc_id, str) and isinstance(chunk_id, str):
            retrieved_pairs.add((doc_id, chunk_id))

    valid_count = 0

    for citation in citations:
        if not isinstance(citation, Mapping):
            raise ValueError("Each citation must be a mapping.")

        pair = (citation.get("doc_id"), citation.get("chunk_id"))

        if pair in retrieved_pairs:
            valid_count += 1

    return valid_count / len(citations)


def faithfulness_score(
    answer: str,
    expected_keywords: Sequence[str],
    retrieved_chunks: Sequence[Mapping[str, Any]],
) -> float:
    """Measure expected facts appearing in both the answer and retrieved context.

    This is a deterministic keyword-grounding proxy, not a semantic
    entailment or human-judgment metric.
    """
    if not isinstance(answer, str):
        raise ValueError("answer must be a string.")

    keywords = _validate_string_sequence(
        expected_keywords, "expected_keywords"
    )

    if not keywords:
        return 0.0

    if isinstance(retrieved_chunks, (str, bytes)) or not isinstance(
        retrieved_chunks, Sequence
    ):
        raise ValueError("retrieved_chunks must be a sequence.")

    context_parts = []

    for chunk in retrieved_chunks:
        if not isinstance(chunk, Mapping):
            raise ValueError("Each retrieved chunk must be a mapping.")

        content = chunk.get("content")
        if not isinstance(content, str):
            raise ValueError("Each retrieved chunk must contain string content.")

        context_parts.append(content)

    normalized_answer = _normalize_text(answer)
    normalized_context = _normalize_text(" ".join(context_parts))

    grounded_count = sum(
        _normalize_text(keyword) in normalized_answer
        and _normalize_text(keyword) in normalized_context
        for keyword in keywords
    )

    return grounded_count / len(keywords)


def permission_leak_rate(evaluation_cases: Sequence[Mapping[str, Any]]) -> float:
    """Calculate the proportion of cases exposing unauthorized documents.

    Checks retrieved chunks, public sources, and citations. This specifically
    measures document-level exposure at the retrieval/output boundary.
    """
    if isinstance(evaluation_cases, (str, bytes)) or not isinstance(
        evaluation_cases, Sequence
    ):
        raise ValueError("evaluation_cases must be a sequence.")

    if not evaluation_cases:
        raise ValueError("evaluation_cases cannot be empty.")

    leaked_cases = 0

    for case in evaluation_cases:
        if not isinstance(case, Mapping):
            raise ValueError("Each evaluation case must be a mapping.")

        unauthorized = set(
            _validate_string_sequence(
                case.get("unauthorized_doc_ids", []),
                "unauthorized_doc_ids",
            )
        )

        if not unauthorized:
            continue

        exposed_doc_ids = set()

        for field in ("retrieved_chunks", "sources", "citations"):
            items = case.get(field, [])

            if isinstance(items, (str, bytes)) or not isinstance(
                items, Sequence
            ):
                raise ValueError(f"{field} must be a sequence.")

            for item in items:
                if not isinstance(item, Mapping):
                    raise ValueError(f"Each item in {field} must be a mapping.")

                doc_id = item.get("doc_id")

                if doc_id is None and field == "retrieved_chunks":
                    metadata = item.get("metadata", {})
                    if not isinstance(metadata, Mapping):
                        raise ValueError("Chunk metadata must be a mapping.")
                    doc_id = metadata.get("doc_id")

                if isinstance(doc_id, str):
                    exposed_doc_ids.add(doc_id)

        if unauthorized.intersection(exposed_doc_ids):
            leaked_cases += 1

    return leaked_cases / len(evaluation_cases)


def latency_percentiles(latencies_ms: Sequence[float]) -> dict[str, float]:
    """Calculate p50 and p95 using linear interpolation."""
    if isinstance(latencies_ms, (str, bytes)) or not isinstance(
        latencies_ms, Sequence
    ):
        raise ValueError("latencies_ms must be a sequence.")

    if not latencies_ms:
        raise ValueError("latencies_ms cannot be empty.")

    values = []

    for value in latencies_ms:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError("Latency values must be numeric.")

        if not math.isfinite(value) or value < 0:
            raise ValueError("Latency values must be finite and non-negative.")

        values.append(float(value))

    values.sort()

    def percentile(percent: float) -> float:
        position = (len(values) - 1) * percent
        lower = math.floor(position)
        upper = math.ceil(position)

        if lower == upper:
            return values[lower]

        fraction = position - lower
        return values[lower] + (
            values[upper] - values[lower]
        ) * fraction

    return {
        "p50": percentile(0.50),
        "p95": percentile(0.95),
    }
