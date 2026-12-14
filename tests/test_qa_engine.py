
import pytest

from unittest.mock import Mock

from app.generation.answer_generator import AnswerGeneratorError
from app.generation.qa_engine import (
    QAEngine,
    QAEngineError,
    QAGenerationError,
    QARetrievalError,
)
from app.retrieval.hybrid_retriever import HybridRetrieverError


def make_chunk(
    chunk_id="finance-001:00001",
    doc_id="finance-001",
    content="The company's Q3 revenue was 50 million.",
    allowed_roles=None,
):
    if allowed_roles is None:
        allowed_roles = ["finance_manager", "executive"]

    return {
        "chunk_id": chunk_id,
        "content": content,
        "metadata": {
            "doc_id": doc_id,
            "title": "Q3 Financial Report",
            "department": "finance",
            "sensitivity": "restricted",
            "allowed_roles": allowed_roles,
            "source_path": "finance/q3_report.md",
        },
        "semantic_score": 0.91,
        "keyword_score": 4.5,
        "semantic_rank": 1,
        "keyword_rank": 2,
        "rrf_score": 0.0325,
    }


@pytest.fixture
def retriever():
    return Mock()


@pytest.fixture
def answer_generator():
    return Mock()


@pytest.fixture
def qa_engine(retriever, answer_generator):
    return QAEngine(
        retriever=retriever,
        answer_generator=answer_generator,
    )


# ---------------------------------------------------------
# Constructor tests
# ---------------------------------------------------------

def test_constructor_accepts_valid_dependencies(
    retriever,
    answer_generator,
):
    engine = QAEngine(
        retriever=retriever,
        answer_generator=answer_generator,
    )

    assert engine.retriever is retriever
    assert engine.answer_generator is answer_generator
    assert engine.top_k == 5


def test_constructor_accepts_custom_top_k(
    retriever,
    answer_generator,
):
    engine = QAEngine(
        retriever=retriever,
        answer_generator=answer_generator,
        top_k=10,
    )

    assert engine.top_k == 10


@pytest.mark.parametrize("invalid_retriever", [None, object()])
def test_constructor_rejects_invalid_retriever(
    invalid_retriever,
    answer_generator,
):
    with pytest.raises(QAEngineError):
        QAEngine(
            retriever=invalid_retriever,
            answer_generator=answer_generator,
        )


@pytest.mark.parametrize(
    "invalid_generator",
    [None, object()],
)
def test_constructor_rejects_invalid_answer_generator(
    invalid_generator,
    retriever,
):
    with pytest.raises(QAEngineError):
        QAEngine(
            retriever=retriever,
            answer_generator=invalid_generator,
        )


@pytest.mark.parametrize("invalid_top_k", [0, -1, 1.5, True, "5"])
def test_constructor_rejects_invalid_top_k(
    retriever,
    answer_generator,
    invalid_top_k,
):
    with pytest.raises(QAEngineError):
        QAEngine(
            retriever=retriever,
            answer_generator=answer_generator,
            top_k=invalid_top_k,
        )


# ---------------------------------------------------------
# Input validation tests
# ---------------------------------------------------------

@pytest.mark.parametrize(
    "invalid_question",
    ["", " ", None, 123],
)
def test_ask_rejects_invalid_question(
    qa_engine,
    invalid_question,
):
    with pytest.raises(QAEngineError):
        qa_engine.ask(
            question=invalid_question,
            user_role="finance_manager",
        )


@pytest.mark.parametrize(
    "invalid_role",
    ["", " ", None, "unknown_role", 123],
)
def test_ask_rejects_invalid_user_role(
    qa_engine,
    invalid_role,
):
    with pytest.raises(QAEngineError):
        qa_engine.ask(
            question="What was the Q3 revenue?",
            user_role=invalid_role,
        )


# ---------------------------------------------------------
# Retrieval tests
# ---------------------------------------------------------

def test_ask_passes_question_role_and_top_k_to_retriever(
    qa_engine,
    retriever,
    answer_generator,
):
    chunk = make_chunk()
    retriever.search.return_value = [chunk]
    answer_generator.generate_answer.return_value = "Revenue was 50 million."

    answer, chunks = qa_engine.ask(
        question="  What was the Q3 revenue?  ",
        user_role="FINANCE_MANAGER",
    )

    retriever.search.assert_called_once_with(
        query="What was the Q3 revenue?",
        user_role="finance_manager",
        top_k=5,
    )

    assert answer == "Revenue was 50 million."
    assert chunks == [chunk]


def test_ask_returns_exact_refusal_when_no_chunks_found(
    qa_engine,
    retriever,
    answer_generator,
):
    retriever.search.return_value = []

    answer, chunks = qa_engine.ask(
        question="What was the Q3 revenue?",
        user_role="intern",
    )

    assert answer == "I don't have enough information to answer that."
    assert chunks == []

    answer_generator.generate_answer.assert_not_called()


def test_ask_does_not_call_generator_when_retrieval_is_empty(
    qa_engine,
    retriever,
    answer_generator,
):
    retriever.search.return_value = []

    qa_engine.ask(
        question="What is the leave policy?",
        user_role="employee",
    )

    answer_generator.generate_answer.assert_not_called()


def test_ask_passes_only_retrieved_chunks_to_generator(
    qa_engine,
    retriever,
    answer_generator,
):
    authorized_chunk = make_chunk()
    retriever.search.return_value = [authorized_chunk]
    answer_generator.generate_answer.return_value = "Revenue was 50 million."

    qa_engine.ask(
        question="What was the Q3 revenue?",
        user_role="finance_manager",
    )

    answer_generator.generate_answer.assert_called_once_with(
        question="What was the Q3 revenue?",
        retrieved_chunks=[authorized_chunk],
    )


def test_ask_preserves_retrieved_source_metadata_and_scores(
    qa_engine,
    retriever,
    answer_generator,
):
    chunk = make_chunk()
    retriever.search.return_value = [chunk]
    answer_generator.generate_answer.return_value = "Revenue was 50 million."

    answer, chunks = qa_engine.ask(
        question="What was the Q3 revenue?",
        user_role="finance_manager",
    )

    assert chunks[0]["chunk_id"] == "finance-001:00001"
    assert chunks[0]["metadata"]["doc_id"] == "finance-001"
    assert chunks[0]["semantic_score"] == 0.91
    assert chunks[0]["keyword_score"] == 4.5
    assert chunks[0]["rrf_score"] == 0.0325


# ---------------------------------------------------------
# Retrieval error tests
# ---------------------------------------------------------

def test_ask_wraps_hybrid_retrieval_error(
    qa_engine,
    retriever,
):
    retriever.search.side_effect = HybridRetrieverError(
        "Vector search failed."
    )

    with pytest.raises(QARetrievalError, match="Document retrieval failed"):
        qa_engine.ask(
            question="What was the Q3 revenue?",
            user_role="finance_manager",
        )


def test_ask_wraps_unexpected_retrieval_error(
    qa_engine,
    retriever,
):
    retriever.search.side_effect = RuntimeError("Unexpected failure.")

    with pytest.raises(QARetrievalError, match="Unexpected retrieval error"):
        qa_engine.ask(
            question="What was the Q3 revenue?",
            user_role="finance_manager",
        )


@pytest.mark.parametrize(
    "invalid_results",
    [
        None,
        {},
        "invalid",
        [None],
        ["invalid"],
        [123],
    ],
)
def test_ask_rejects_invalid_retriever_results(
    qa_engine,
    retriever,
    answer_generator,
    invalid_results,
):
    retriever.search.return_value = invalid_results

    with pytest.raises(QARetrievalError):
        qa_engine.ask(
            question="What was the Q3 revenue?",
            user_role="finance_manager",
        )

    answer_generator.generate_answer.assert_not_called()


def test_ask_rejects_chunk_with_missing_chunk_id(
    qa_engine,
    retriever,
):
    chunk = make_chunk()
    chunk["chunk_id"] = ""

    retriever.search.return_value = [chunk]

    with pytest.raises(QARetrievalError, match="invalid chunk ID"):
        qa_engine.ask(
            question="What was the Q3 revenue?",
            user_role="finance_manager",
        )


def test_ask_rejects_chunk_with_empty_content(
    qa_engine,
    retriever,
):
    chunk = make_chunk()
    chunk["content"] = " "

    retriever.search.return_value = [chunk]

    with pytest.raises(QARetrievalError, match="invalid content"):
        qa_engine.ask(
            question="What was the Q3 revenue?",
            user_role="finance_manager",
        )


def test_ask_rejects_chunk_with_missing_document_id(
    qa_engine,
    retriever,
):
    chunk = make_chunk()
    chunk["metadata"]["doc_id"] = ""

    retriever.search.return_value = [chunk]

    with pytest.raises(QARetrievalError, match="document ID"):
        qa_engine.ask(
            question="What was the Q3 revenue?",
            user_role="finance_manager",
        )


@pytest.mark.parametrize(
    "invalid_allowed_roles",
    [None, [], "finance_manager", 123],
)
def test_ask_rejects_invalid_access_metadata(
    qa_engine,
    retriever,
    invalid_allowed_roles,
):
    chunk = make_chunk()
    chunk["metadata"]["allowed_roles"] = invalid_allowed_roles
    retriever.search.return_value = [chunk]

    with pytest.raises(QARetrievalError, match="access metadata"):
        qa_engine.ask(
            question="What was the Q3 revenue?",
            user_role="finance_manager",
        )


# ---------------------------------------------------------
# Generation error tests
# ---------------------------------------------------------

def test_ask_wraps_answer_generator_error(
    qa_engine,
    retriever,
    answer_generator,
):
    retriever.search.return_value = [make_chunk()]
    answer_generator.generate_answer.side_effect = AnswerGeneratorError(
        "Ollama is unavailable."
    )

    with pytest.raises(
        QAGenerationError,
        match="Answer generation failed",
    ):
        qa_engine.ask(
            question="What was the Q3 revenue?",
            user_role="finance_manager",
        )


def test_ask_wraps_unexpected_generation_error(
    qa_engine,
    retriever,
    answer_generator,
):
    retriever.search.return_value = [make_chunk()]
    answer_generator.generate_answer.side_effect = RuntimeError(
        "Unexpected generation failure."
    )

    with pytest.raises(
        QAGenerationError,
        match="Unexpected generation error",
    ):
        qa_engine.ask(
            question="What was the Q3 revenue?",
            user_role="finance_manager",
        )

@pytest.mark.parametrize(
    "invalid_answer",
    [None, "", "   ", 123, [], {}],
)
def test_ask_rejects_invalid_generated_answer(
    qa_engine,
    retriever,
    answer_generator,
    invalid_answer,
):
    retriever.search.return_value = [make_chunk()]
    answer_generator.generate_answer.return_value = invalid_answer

    with pytest.raises(
        QAGenerationError,
        match="Answer generator returned an invalid answer",
    ):
        qa_engine.ask(
            question="What was the Q3 revenue?",
            user_role="finance_manager",
        )


def test_ask_returns_generated_answer_and_retrieved_chunks(
    qa_engine,
    retriever,
    answer_generator,
):
    chunk = make_chunk()
    retriever.search.return_value = [chunk]
    answer_generator.generate_answer.return_value = (
        "The company's Q3 revenue was 50 million."
    )

    answer, chunks = qa_engine.ask(
        question="What was the Q3 revenue?",
        user_role="finance_manager",
    )

    assert answer == "The company's Q3 revenue was 50 million."
    assert chunks == [chunk]


# ---------------------------------------------------------
# Permission-boundary tests
# ---------------------------------------------------------

def test_intern_cannot_receive_restricted_revenue_chunk(
    qa_engine,
    retriever,
    answer_generator,
):
    # The retriever is responsible for filtering this restricted
    # document. An intern receives no authorized result.
    retriever.search.return_value = []

    answer, chunks = qa_engine.ask(
        question="What was the Q3 revenue?",
        user_role="intern",
    )

    assert answer == "I don't have enough information to answer that."
    assert chunks == []
    answer_generator.generate_answer.assert_not_called()


def test_qa_engine_does_not_reveal_inaccessible_document_details(
    qa_engine,
    retriever,
    answer_generator,
):
    retriever.search.return_value = []

    answer, chunks = qa_engine.ask(
        question="What was the Q3 revenue?",
        user_role="intern",
    )

    assert "finance-001" not in answer
    assert "restricted" not in answer
    assert "revenue" not in answer.lower()
    assert chunks == []
    answer_generator.generate_answer.assert_not_called()


def test_authorized_finance_manager_can_receive_restricted_chunk(
    qa_engine,
    retriever,
    answer_generator,
):
    chunk = make_chunk()
    retriever.search.return_value = [chunk]
    answer_generator.generate_answer.return_value = "Revenue was 50 million."

    answer, chunks = qa_engine.ask(
        question="What was the Q3 revenue?",
        user_role="finance_manager",
    )

    assert answer == "Revenue was 50 million."
    assert chunks == [chunk]
    answer_generator.generate_answer.assert_called_once()

# ---------------------------------------------------------
# Detailed QA and trace-support tests
# ---------------------------------------------------------

def test_ask_with_details_returns_answer_prompt_and_timings(
    qa_engine, retriever, answer_generator
):
    chunk = make_chunk()
    prompt = "DOCUMENT CONTEXT:\n\nQ3 revenue was 50 million."

    retriever.search.return_value = [chunk]
    answer_generator.build_user_prompt.return_value = prompt
    answer_generator.generate_answer_from_prompt.return_value = "Grounded answer."

    result = qa_engine.ask_with_details(
        question="What was Q3 revenue?",
        user_role="finance_manager",
    )

    assert result["answer"] == "Grounded answer."
    assert result["retrieved_chunks"] == [chunk]
    assert result["prompt"] == prompt

    timings = result["stage_latencies_ms"]
    assert set(timings) == {
        "retrieval_ms", "prompt_build_ms", "generation_ms", "total_ms"
    }
    assert all(isinstance(value, float) and value >= 0 for value in timings.values())


def test_ask_with_details_reuses_exact_prompt_once(
    qa_engine, retriever, answer_generator
):
    chunk = make_chunk()
    prompt = "This exact prompt must reach the model."

    retriever.search.return_value = [chunk]
    answer_generator.build_user_prompt.return_value = prompt
    answer_generator.generate_answer_from_prompt.return_value = "Grounded answer."

    result = qa_engine.ask_with_details(
        question="What was Q3 revenue?",
        user_role="finance_manager",
    )

    answer_generator.build_user_prompt.assert_called_once_with(
        question="What was Q3 revenue?",
        retrieved_chunks=[chunk],
    )
    answer_generator.generate_answer_from_prompt.assert_called_once_with(prompt)
    answer_generator.generate_answer.assert_not_called()
    assert result["prompt"] == prompt


def test_ask_with_details_returns_exact_refusal_when_no_chunks_found(
    qa_engine, retriever, answer_generator
):
    retriever.search.return_value = []

    result = qa_engine.ask_with_details(
        question="What was Q3 revenue?",
        user_role="intern",
    )

    assert result["answer"] == QAEngine.REFUSAL_ANSWER
    assert result["retrieved_chunks"] == []
    assert result["prompt"] == ""
    assert result["stage_latencies_ms"]["prompt_build_ms"] == 0.0
    assert result["stage_latencies_ms"]["generation_ms"] == 0.0
    answer_generator.build_user_prompt.assert_not_called()
    answer_generator.generate_answer_from_prompt.assert_not_called()


def test_ask_with_details_wraps_prompt_building_error(
    qa_engine, retriever, answer_generator
):
    retriever.search.return_value = [make_chunk()]
    answer_generator.build_user_prompt.side_effect = RuntimeError(
        "Prompt construction failed."
    )

    with pytest.raises(QAGenerationError, match="Prompt construction failed"):
        qa_engine.ask_with_details(
            question="What was Q3 revenue?",
            user_role="finance_manager",
        )

    answer_generator.generate_answer_from_prompt.assert_not_called()


def test_ask_with_details_wraps_generation_error(
    qa_engine, retriever, answer_generator
):
    retriever.search.return_value = [make_chunk()]
    answer_generator.build_user_prompt.return_value = "Valid prompt."
    answer_generator.generate_answer_from_prompt.side_effect = AnswerGeneratorError(
        "Ollama unavailable."
    )

    with pytest.raises(QAGenerationError, match="Answer generation failed"):
        qa_engine.ask_with_details(
            question="What was Q3 revenue?",
            user_role="finance_manager",
        )
