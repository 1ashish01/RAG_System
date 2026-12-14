
from time import perf_counter
from typing import Any

from app.generation.answer_generator import (
    AnswerGenerator,
    AnswerGeneratorError,
)
from app.retrieval.hybrid_retriever import (
    HybridRetriever,
    HybridRetrieverError,
)
from app.security.access_control import UserRole


class QAEngineError(Exception):
    """Raised when the QA pipeline encounters an error."""


class QARetrievalError(QAEngineError):
    """Raised when document retrieval fails."""


class QAGenerationError(QAEngineError):
    """Raised when answer generation fails."""


class QAEngine:
    """
    Orchestrate permission-filtered retrieval and answer generation.

    The hybrid retriever enforces role-based access control before
    returning document chunks. Only those returned chunks are passed
    to the answer generator.
    """

    DEFAULT_TOP_K = 5

    REFUSAL_ANSWER = (
        "I don't have enough information to answer that."
    )

    def __init__(
        self,
        retriever: HybridRetriever,
        answer_generator: AnswerGenerator,
        top_k: int = DEFAULT_TOP_K,
    ) -> None:
        if retriever is None or not callable(
            getattr(retriever, "search", None)
        ):
            raise QAEngineError(
                "A valid hybrid retriever must be provided."
            )

        if answer_generator is None or not callable(
            getattr(answer_generator, "generate_answer", None)
        ):
            raise QAEngineError(
                "A valid answer generator must be provided."
            )

        if (
            isinstance(top_k, bool)
            or not isinstance(top_k, int)
            or top_k <= 0
        ):
            raise QAEngineError(
                "top_k must be a positive integer."
            )

        self.retriever = retriever
        self.answer_generator = answer_generator
        self.top_k = top_k

    @staticmethod
    def _validate_question(question: str) -> None:
        """Validate the user's question."""

        if not isinstance(question, str) or not question.strip():
            raise QAEngineError(
                "Question must be a non-empty string."
            )

    @staticmethod
    def _validate_user_role(user_role: str) -> None:
        """Validate that the supplied role is recognized."""

        try:
            UserRole(user_role.strip().lower())
        except (ValueError, AttributeError):
            raise QAEngineError(
                f"Invalid user role: {user_role}"
            ) from None

    @staticmethod
    def _validate_retrieved_chunks(
        chunks: list[dict[str, Any]],
    ) -> None:
        """
        Validate the structure of results before generation.

        This is a defensive check. Authorization itself is enforced
        inside the vector and BM25 retrievers.
        """

        if not isinstance(chunks, list):
            raise QARetrievalError(
                "Retriever must return a list of chunks."
            )

        for index, chunk in enumerate(chunks):
            if not isinstance(chunk, dict):
                raise QARetrievalError(
                    f"Retrieved result at index {index} "
                    "must be a dictionary."
                )

            chunk_id = chunk.get("chunk_id")
            content = chunk.get("content")
            metadata = chunk.get("metadata")

            if not isinstance(chunk_id, str) or not chunk_id.strip():
                raise QARetrievalError(
                    f"Retrieved result at index {index} "
                    "has an invalid chunk ID."
                )

            if not isinstance(content, str) or not content.strip():
                raise QARetrievalError(
                    f"Retrieved chunk {chunk_id} "
                    "has invalid content."
                )

            if not isinstance(metadata, dict):
                raise QARetrievalError(
                    f"Retrieved chunk {chunk_id} "
                    "has invalid metadata."
                )

            doc_id = metadata.get("doc_id")

            if not isinstance(doc_id, str) or not doc_id.strip():
                raise QARetrievalError(
                    f"Retrieved chunk {chunk_id} "
                    "has no valid document ID."
                )

            allowed_roles = metadata.get("allowed_roles")

            if (
                not isinstance(allowed_roles, list)
                or not allowed_roles
            ):
                raise QARetrievalError(
                    f"Retrieved chunk {chunk_id} "
                    "has invalid access metadata."
                )

    def ask_with_details(
        self,
        question: str,
        user_role: str,
    ) -> dict[str, Any]:
        """
        Retrieve authorized chunks, generate an answer, and return
        prompt and stage timing details for trace logging.
        """

        total_start = perf_counter()

        self._validate_question(question)
        self._validate_user_role(user_role)

        normalized_question = question.strip()
        normalized_role = user_role.strip().lower()

        # Stage 1: Permission-filtered hybrid retrieval.
        retrieval_start = perf_counter()

        try:
            retrieved_chunks = self.retriever.search(
                query=normalized_question,
                user_role=normalized_role,
                top_k=self.top_k,
            )

            self._validate_retrieved_chunks(retrieved_chunks)

        except HybridRetrieverError as exc:
            raise QARetrievalError(
                f"Document retrieval failed: {exc}"
            ) from exc
        except QARetrievalError:
            raise
        except Exception as exc:
            raise QARetrievalError(
                f"Unexpected retrieval error: {exc}"
            ) from exc

        retrieval_ms = (
            perf_counter() - retrieval_start
        ) * 1000

        # Stage 2: Refuse if no authorized context is available.
        if not retrieved_chunks:
            total_ms = (perf_counter() - total_start) * 1000

            return {
                "answer": self.REFUSAL_ANSWER,
                "retrieved_chunks": [],
                "prompt": "",
                "stage_latencies_ms": {
                    "retrieval_ms": round(retrieval_ms, 3),
                    "prompt_build_ms": 0.0,
                    "generation_ms": 0.0,
                    "total_ms": round(total_ms, 3),
                },
            }

        # Stage 3: Build the exact user prompt.
        prompt_start = perf_counter()

        try:
            prompt_builder = getattr(
                self.answer_generator,
                "build_user_prompt",
                None,
            )

            if not callable(prompt_builder):
                raise QAGenerationError(
                    "Answer generator must provide "
                    "build_user_prompt()."
                )

            prompt = prompt_builder(
                question=normalized_question,
                retrieved_chunks=retrieved_chunks,
            )

            if not isinstance(prompt, str) or not prompt.strip():
                raise QAGenerationError(
                    "Answer generator produced an invalid prompt."
                )

        except QAGenerationError:
            raise
        except Exception as exc:
            raise QAGenerationError(
                f"Prompt construction failed: {exc}"
            ) from exc

        prompt_build_ms = (
            perf_counter() - prompt_start
        ) * 1000

        # Stage 4: Generate a grounded answer.
        generation_start = perf_counter()

        try:
            generate_from_prompt = getattr(
            self.answer_generator,
            "generate_answer_from_prompt",
                None,
            )

            if not callable(generate_from_prompt):
                raise QAGenerationError(
                    "Answer generator must provide "
                    "generate_answer_from_prompt()."
                )

            answer = generate_from_prompt(prompt)
            if not isinstance(answer, str) or not answer.strip():
                raise QAGenerationError(
                    "Answer generator returned an invalid answer."
                )

        except AnswerGeneratorError as exc:
            raise QAGenerationError(
                f"Answer generation failed: {exc}"
            ) from exc
        except QAGenerationError:
            raise
        except Exception as exc:
            raise QAGenerationError(
                f"Unexpected generation error: {exc}"
            ) from exc

        generation_ms = (
            perf_counter() - generation_start
        ) * 1000

        total_ms = (perf_counter() - total_start) * 1000

        return {
            "answer": answer,
            "retrieved_chunks": retrieved_chunks,
            "prompt": prompt,
            "stage_latencies_ms": {
                "retrieval_ms": round(retrieval_ms, 3),
                "prompt_build_ms": round(prompt_build_ms, 3),
                "generation_ms": round(generation_ms, 3),
                "total_ms": round(total_ms, 3),
            },
        }

    def ask(
        self,
        question: str,
        user_role: str,
    ) -> tuple[str, list[dict[str, Any]]]:
        """
        Retrieve authorized chunks and generate a grounded answer.

        Returns:
            A tuple containing:
                - Generated answer or exact refusal.
                - Retrieved chunks with source metadata and scores.
        """

        self._validate_question(question)
        self._validate_user_role(user_role)

        normalized_role = user_role.strip().lower()

        # Stage 1: Permission-filtered hybrid retrieval.
        try:
            retrieved_chunks = self.retriever.search(
                query=question.strip(),
                user_role=normalized_role,
                top_k=self.top_k,
            )

            self._validate_retrieved_chunks(retrieved_chunks)

        except HybridRetrieverError as exc:
            raise QARetrievalError(
                f"Document retrieval failed: {exc}"
            ) from exc
        except QARetrievalError:
            raise
        except Exception as exc:
            raise QARetrievalError(
                f"Unexpected retrieval error: {exc}"
            ) from exc

        # Stage 2: Refuse when no authorized context is available.
        if not retrieved_chunks:
            return self.REFUSAL_ANSWER, []

        # Stage 3: Generate an answer using authorized context only.
        try:

            answer = self.answer_generator.generate_answer(
                question=question.strip(),
                retrieved_chunks=retrieved_chunks,
            )

            if not isinstance(answer, str) or not answer.strip():
                raise QAGenerationError(
                    "Answer generator returned an invalid answer."
                )

        except AnswerGeneratorError as exc:
            raise QAGenerationError(
                f"Answer generation failed: {exc}"
            ) from exc
        except Exception as exc:
            raise QAGenerationError(
                f"Unexpected generation error: {exc}"
            ) from exc

        return answer, retrieved_chunks
