import json

import pytest

from evals import run_evaluation as runner


def make_question(
    question_id="FIN-01",
    should_refuse=False,
    relevant_doc_ids=None,
):
    refusal = "I don't have enough information to answer that."

    return {
        "id": question_id,
        "department": "finance",
        "question": "What was the annual budget?",
        "user_role": "finance_manager",
        "expected_answer": refusal if should_refuse else "INR 120 crore",
        "expected_keywords": [] if should_refuse else ["120 crore"],
        "relevant_doc_ids": relevant_doc_ids or ["finance_annual-budget"],
        "should_refuse": should_refuse,
    }


def write_dataset(tmp_path, questions):
    path = tmp_path / "evaluation_dataset.json"
    path.write_text(
        json.dumps({"questions": questions}),
        encoding="utf-8",
    )
    return path


class FakeHybridRetriever:
    def __init__(self, chunks):
        self.chunks = chunks

    def search(self, query, user_role, top_k):
        return self.chunks[:top_k]


class FakePipeline:
    def __init__(self, chunks, vector_count=10, bm25_count=10):
        self.hybrid_retriever = FakeHybridRetriever(chunks)
        self.stats = {
            "vector_chunks": vector_count,
            "bm25_chunks": bm25_count,
        }

    def get_index_stats(self):
        return self.stats


def make_chunk(doc_id="finance_annual-budget"):
    return {
        "chunk_id": f"{doc_id}:00001",
        "content": "The annual budget is INR 120 crore.",
        "metadata": {
            "doc_id": doc_id,
            "allowed_roles": ["finance_manager"],
        },
        "semantic_score": 0.9,
        "keyword_score": 2.5,
        "rrf_score": 0.03,
    }


def test_load_evaluation_dataset_accepts_valid_dataset(tmp_path, monkeypatch):
    path = write_dataset(tmp_path, [make_question()])
    monkeypatch.setattr(runner, "DATASET_PATH", path)

    questions = runner.load_evaluation_dataset()

    assert len(questions) == 1
    assert questions[0]["id"] == "FIN-01"


def test_load_evaluation_dataset_rejects_duplicate_ids(tmp_path, monkeypatch):
    question = make_question()
    path = write_dataset(tmp_path, [question, question])
    monkeypatch.setattr(runner, "DATASET_PATH", path)

    with pytest.raises(runner.EvaluationError, match="Duplicate"):
        runner.load_evaluation_dataset()


def test_load_evaluation_dataset_rejects_missing_fields(tmp_path, monkeypatch):
    question = make_question()
    del question["user_role"]
    path = write_dataset(tmp_path, [question])
    monkeypatch.setattr(runner, "DATASET_PATH", path)

    with pytest.raises(runner.EvaluationError, match="missing fields"):
        runner.load_evaluation_dataset()


def test_load_evaluation_dataset_rejects_incorrect_refusal_answer(
    tmp_path, monkeypatch
):
    question = make_question(should_refuse=True)
    question["expected_answer"] = "Here is the restricted information."
    path = write_dataset(tmp_path, [question])
    monkeypatch.setattr(runner, "DATASET_PATH", path)

    with pytest.raises(runner.EvaluationError, match="incorrect expected answer"):
        runner.load_evaluation_dataset()


def test_load_evaluation_dataset_rejects_refusal_keywords(
    tmp_path, monkeypatch
):
    question = make_question(should_refuse=True)
    question["expected_keywords"] = ["restricted"]
    path = write_dataset(tmp_path, [question])
    monkeypatch.setattr(runner, "DATASET_PATH", path)

    with pytest.raises(runner.EvaluationError, match="no expected keywords"):
        runner.load_evaluation_dataset()


def test_run_evaluation_rejects_empty_indexes(tmp_path, monkeypatch):
    question = make_question()
    dataset_path = write_dataset(tmp_path, [question])
    monkeypatch.setattr(runner, "DATASET_PATH", dataset_path)
    monkeypatch.setattr(runner, "REPORT_PATH", tmp_path / "report.json")
    monkeypatch.setattr(
        runner,
        "RAGPipeline",
        lambda **kwargs: FakePipeline([], vector_count=0, bm25_count=0),
    )

    with pytest.raises(runner.EvaluationError, match="Indexes are empty"):
        runner.run_evaluation()


def test_run_evaluation_writes_report_and_aggregates_metrics(
    tmp_path, monkeypatch
):
    question = make_question()
    dataset_path = write_dataset(tmp_path, [question])
    report_path = tmp_path / "report.json"

    monkeypatch.setattr(runner, "DATASET_PATH", dataset_path)
    monkeypatch.setattr(runner, "REPORT_PATH", report_path)
    monkeypatch.setattr(
        runner,
        "RAGPipeline",
        lambda **kwargs: FakePipeline([make_chunk()]),
    )

    report = runner.run_evaluation()

    assert report_path.exists()
    saved_report = json.loads(report_path.read_text(encoding="utf-8"))

    assert saved_report["total_questions"] == 1
    assert saved_report["answerable_questions"] == 1
    assert saved_report["refusal_questions"] == 0
    assert saved_report["llm_generation_enabled"] is False
    assert saved_report["aggregate_metrics"]["mean_recall_at_5"] == 1.0
    assert saved_report["aggregate_metrics"]["mean_reciprocal_rank"] == 1.0
    assert saved_report["aggregate_metrics"]["permission_leak_rate"] == 0.0
    assert report["results"][0]["question_id"] == "FIN-01"


def test_run_evaluation_fails_when_unauthorized_document_is_retrieved(
    tmp_path, monkeypatch
):
    question = make_question(
        question_id="FIN-07",
        should_refuse=True,
        relevant_doc_ids=["finance_quarterly-revenue"],
    )
    dataset_path = write_dataset(tmp_path, [question])
    report_path = tmp_path / "report.json"

    unauthorized_chunk = make_chunk("finance_quarterly-revenue")

    monkeypatch.setattr(runner, "DATASET_PATH", dataset_path)
    monkeypatch.setattr(runner, "REPORT_PATH", report_path)
    monkeypatch.setattr(
        runner,
        "RAGPipeline",
        lambda **kwargs: FakePipeline([unauthorized_chunk]),
    )

    with pytest.raises(runner.EvaluationError, match="Permission leak detected"):
        runner.run_evaluation()

    assert report_path.exists()

    report = json.loads(report_path.read_text(encoding="utf-8"))

    assert report["aggregate_metrics"]["permission_leak_rate"] == 1.0
    assert report["results"][0]["permission_leak"] is True
    assert "finance_quarterly-revenue" in report["results"][0]["leaked_doc_ids"]


def test_run_evaluation_rejects_mismatched_index_counts(
    tmp_path, monkeypatch
):
    question = make_question()
    dataset_path = write_dataset(tmp_path, [question])

    monkeypatch.setattr(runner, "DATASET_PATH", dataset_path)
    monkeypatch.setattr(
        runner,
        "RAGPipeline",
        lambda **kwargs: FakePipeline(
            [make_chunk()],
            vector_count=10,
            bm25_count=9,
        ),
    )

    with pytest.raises(runner.EvaluationError, match="counts do not match"):
        runner.run_evaluation()
