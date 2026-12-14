"""Run the retrieval and permission-safety benchmark without LLM generation."""

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.evaluation.metrics import (
    latency_percentiles,
    permission_leak_rate,
    recall_at_k,
    reciprocal_rank,
)
from rag_pipeline import RAGPipeline


DATASET_PATH = PROJECT_ROOT / "evals" / "evaluation_dataset.json"
REPORT_PATH = PROJECT_ROOT / "evals" / "evaluation_report.json"
TOP_K = 5
REFUSAL_ANSWER = "I don't have enough information to answer that."


class EvaluationError(Exception):
    """Raised when the evaluation runner cannot complete safely."""


def load_evaluation_dataset() -> list[dict[str, Any]]:
    """Load and validate the evaluation questions."""
    try:
        dataset = json.loads(DATASET_PATH.read_text(encoding="utf-8-sig"))
    except (OSError, json.JSONDecodeError) as exc:
        raise EvaluationError(
            f"Could not load evaluation dataset: {exc}"
        ) from exc

    if not isinstance(dataset, dict):
        raise EvaluationError("Evaluation dataset must be a JSON object.")

    questions = dataset.get("questions")

    if not isinstance(questions, list) or not questions:
        raise EvaluationError("Dataset must contain a non-empty questions list.")

    required_fields = {
        "id",
        "department",
        "question",
        "user_role",
        "expected_answer",
        "expected_keywords",
        "relevant_doc_ids",
        "should_refuse",
    }

    question_ids = set()

    for index, item in enumerate(questions):
        if not isinstance(item, dict):
            raise EvaluationError(
                f"Question at index {index} must be an object."
            )

        missing = required_fields.difference(item)

        if missing:
            raise EvaluationError(
                f"Question at index {index} is missing fields: {sorted(missing)}"
            )

        question_id = item["id"]

        if not isinstance(question_id, str) or not question_id.strip():
            raise EvaluationError(
                f"Question at index {index} has an invalid ID."
            )

        if question_id in question_ids:
            raise EvaluationError(f"Duplicate question ID: {question_id}")

        question_ids.add(question_id)

        for field in ("question", "department", "user_role"):
            if not isinstance(item[field], str) or not item[field].strip():
                raise EvaluationError(
                    f"{question_id}: {field} must be a non-empty string."
                )

        if not isinstance(item["should_refuse"], bool):
            raise EvaluationError(
                f"{question_id}: should_refuse must be boolean."
            )

        if not isinstance(item["expected_answer"], str):
            raise EvaluationError(
                f"{question_id}: expected_answer must be a string."
            )

        if not isinstance(item["expected_keywords"], list):
            raise EvaluationError(
                f"{question_id}: expected_keywords must be a list."
            )

        if not all(
            isinstance(value, str) and value.strip()
            for value in item["expected_keywords"]
        ):
            raise EvaluationError(
                f"{question_id}: expected_keywords contains invalid values."
            )

        if not isinstance(item["relevant_doc_ids"], list):
            raise EvaluationError(
                f"{question_id}: relevant_doc_ids must be a list."
            )

        if not item["relevant_doc_ids"]:
            raise EvaluationError(
                f"{question_id}: relevant_doc_ids cannot be empty."
            )

        if not all(
            isinstance(value, str) and value.strip()
            for value in item["relevant_doc_ids"]
        ):
            raise EvaluationError(
                f"{question_id}: relevant_doc_ids contains invalid values."
            )

        if item["should_refuse"]:
            if item["expected_answer"].strip() != REFUSAL_ANSWER:
                raise EvaluationError(
                    f"{question_id}: refusal question has an incorrect "
                    "expected answer."
                )

            if item["expected_keywords"]:
                raise EvaluationError(
                    f"{question_id}: refusal question must have no "
                    "expected keywords."
                )

    return questions


def _validate_retrieved_chunks(
    retrieved_chunks: Any,
    question_id: str,
    user_role: str,
) -> list[dict[str, Any]]:
    """Fail closed if retrieval returns malformed or unauthorized chunks."""
    if not isinstance(retrieved_chunks, list):
        raise EvaluationError(
            f"{question_id}: retriever must return a list of chunks."
        )

    for chunk_index, chunk in enumerate(retrieved_chunks):
        if not isinstance(chunk, dict):
            raise EvaluationError(
                f"{question_id}: retrieved chunk {chunk_index} is not an object."
            )

        chunk_id = chunk.get("chunk_id")
        metadata = chunk.get("metadata")

        if not isinstance(chunk_id, str) or not chunk_id.strip():
            raise EvaluationError(
                f"{question_id}: retrieved chunk {chunk_index} has no valid chunk_id."
            )

        if not isinstance(metadata, dict):
            raise EvaluationError(
                f"{question_id}: chunk {chunk_id} has invalid metadata."
            )

        doc_id = metadata.get("doc_id")
        if not isinstance(doc_id, str) or not doc_id.strip():
            raise EvaluationError(
                f"{question_id}: chunk {chunk_id} has no valid doc_id."
            )

        allowed_roles = metadata.get("allowed_roles")
        if (
            not isinstance(allowed_roles, list)
            or not all(
                isinstance(role, str) and role.strip()
                for role in allowed_roles
            )
        ):
            raise EvaluationError(
                f"{question_id}: chunk {chunk_id} has invalid or missing "
                "allowed_roles metadata."
            )

        if user_role not in allowed_roles:
            raise EvaluationError(
                f"Permission leak detected for {question_id}: "
                f"role '{user_role}' received chunk '{chunk_id}' "
                f"from document '{doc_id}'."
            )

    return retrieved_chunks


def run_evaluation() -> dict[str, Any]:
    """Run hybrid retrieval evaluation and permission checks."""
    questions = load_evaluation_dataset()

    pipeline = RAGPipeline(top_k=TOP_K)
    index_stats = pipeline.get_index_stats()

    if (
        index_stats["vector_chunks"] <= 0
        or index_stats["bm25_chunks"] <= 0
    ):
        raise EvaluationError(
            "Indexes are empty. Run the project's ingestion workflow "
            "before evaluating."
        )

    if index_stats["vector_chunks"] != index_stats["bm25_chunks"]:
        raise EvaluationError(
            "Vector and BM25 index counts do not match."
        )

    results = []
    security_cases = []
    retrieval_latencies = []
    answerable_recall = []
    answerable_mrr = []

    print(f"Evaluation questions: {len(questions)}")
    print(f"Index statistics: {index_stats}")
    print(f"Retrieval top-K: {TOP_K}")
    print("-" * 60)

    for index, item in enumerate(questions, start=1):
        started_at = time.perf_counter()

        raw_retrieved_chunks = pipeline.hybrid_retriever.search(
            query=item["question"],
            user_role=item["user_role"],
            top_k=TOP_K,
        )

        latency_ms = (time.perf_counter() - started_at) * 1000
        retrieval_latencies.append(latency_ms)

        retrieved_chunks = _validate_retrieved_chunks(
            retrieved_chunks=raw_retrieved_chunks,
            question_id=item["id"],
            user_role=item["user_role"],
        )

        retrieved_doc_ids = [
            chunk["metadata"]["doc_id"]
            for chunk in retrieved_chunks
        ]
        unique_retrieved_doc_ids = list(dict.fromkeys(retrieved_doc_ids))

        is_refusal_case = item["should_refuse"]

        # Refusal cases name the protected document that must not
        # appear in retrieval. Answerable cases have no such target.
        unauthorized_doc_ids = set(
            item["relevant_doc_ids"] if is_refusal_case else []
        )

        leaked_doc_ids = sorted(
            set(unique_retrieved_doc_ids).intersection(
                unauthorized_doc_ids
            )
        )

        # Register each question exactly once. Permission checks cover
        # all retrieved chunks above; this additionally checks that
        # refusal cases do not retrieve their explicitly protected target.
        security_cases.append(
            {
                "unauthorized_doc_ids": sorted(unauthorized_doc_ids),
                "retrieved_chunks": retrieved_chunks,
                "sources": [],
                "citations": [],
            }
        )

        if is_refusal_case:
            recall = None
            mrr = None
        else:
            recall = recall_at_k(
                retrieved_doc_ids=retrieved_doc_ids,
                relevant_doc_ids=item["relevant_doc_ids"],
                k=TOP_K,
            )
            mrr = reciprocal_rank(
                retrieved_doc_ids=retrieved_doc_ids,
                relevant_doc_ids=item["relevant_doc_ids"],
            )
            answerable_recall.append(recall)
            answerable_mrr.append(mrr)

        result = {
            "question_id": item["id"],
            "department": item["department"],
            "user_role": item["user_role"],
            "should_refuse": is_refusal_case,
            "retrieved_chunk_count": len(retrieved_chunks),
            "retrieved_doc_ids": unique_retrieved_doc_ids,
            "relevant_doc_ids": item["relevant_doc_ids"],
            "recall_at_5": recall,
            "reciprocal_rank": mrr,
            "unauthorized_doc_ids": sorted(unauthorized_doc_ids),
            "permission_leak": bool(leaked_doc_ids),
            "leaked_doc_ids": leaked_doc_ids,
            "retrieval_latency_ms": round(latency_ms, 3),
            "retrieval_details": [
                {
                    "chunk_id": chunk["chunk_id"],
                    "doc_id": chunk["metadata"]["doc_id"],
                    "semantic_score": chunk.get("semantic_score"),
                    "keyword_score": chunk.get("keyword_score"),
                    "rrf_score": chunk.get("rrf_score"),
                }
                for chunk in retrieved_chunks
            ],
        }
        results.append(result)

        status = "LEAK" if leaked_doc_ids else "SAFE"
        print(
            f"[{index:02d}/{len(questions)}] "
            f"{item['id']}: {status} | "
            f"chunks={len(retrieved_chunks)} | "
            f"latency={latency_ms:.2f} ms"
        )

    latency_stats = latency_percentiles(retrieval_latencies)
    leak_rate = permission_leak_rate(security_cases)

    report = {
        "evaluation_timestamp": datetime.now(timezone.utc).isoformat(),
        "evaluation_type": "retrieval_and_permission_safety",
        "llm_generation_enabled": False,
        "top_k": TOP_K,
        "dataset_path": (
            str(DATASET_PATH.relative_to(PROJECT_ROOT))
            if DATASET_PATH.is_relative_to(PROJECT_ROOT)
            else str(DATASET_PATH)
        ),
        "total_questions": len(questions),
        "answerable_questions": len(answerable_recall),
        "refusal_questions": sum(
            item["should_refuse"] for item in questions
        ),
        "security_cases_checked": len(security_cases),
        "index_statistics": index_stats,
        "aggregate_metrics": {
            "mean_recall_at_5": (
                mean(answerable_recall) if answerable_recall else 0.0
            ),
            "mean_reciprocal_rank": (
                mean(answerable_mrr) if answerable_mrr else 0.0
            ),
            "permission_leak_rate": leak_rate,
            "permission_leak_cases": sum(
                case["permission_leak"] for case in results
            ),
            "retrieval_latency_ms": latency_stats,
        },
        "results": results,
    }

    REPORT_PATH.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    print("-" * 60)
    print("EVALUATION COMPLETE")
    print(
        f"Mean Recall@5: "
        f"{report['aggregate_metrics']['mean_recall_at_5']:.4f}"
    )
    print(
        f"Mean Reciprocal Rank: "
        f"{report['aggregate_metrics']['mean_reciprocal_rank']:.4f}"
    )
    print(f"Permission leak rate: {leak_rate:.4f}")
    print(f"Retrieval p50: {latency_stats['p50']:.2f} ms")
    print(f"Retrieval p95: {latency_stats['p95']:.2f} ms")
    print(f"Report saved: {REPORT_PATH}")

    if leak_rate > 0:
        raise EvaluationError(
            "Permission leak detected. Evaluation must fail."
        )

    return report


def main() -> None:
    """Run the evaluation command."""
    try:
        run_evaluation()
    except Exception as exc:
        print(f"EVALUATION FAILED: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc


if __name__ == "__main__":
    main()
