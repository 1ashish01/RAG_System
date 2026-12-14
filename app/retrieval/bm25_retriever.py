
import re
from typing import Any, Sequence
from copy import deepcopy

from rank_bm25 import BM25Okapi

from app.security.access_control import (
    build_access_filter,
    normalize_access_rules,
)


class BM25RetrieverError(Exception):
    """Raised when BM25 indexing or retrieval fails."""


class BM25Retriever:
    """
    Keyword-based retrieval using BM25Okapi.

    Access permissions are validated before documents enter the
    searchable index and enforced again during retrieval.
    """

    def __init__(self) -> None:
        self._chunks: dict[str, dict[str, Any]] = {}
        self._tokenized_documents: dict[str, list[str]] = {}
        self._bm25: BM25Okapi | None = None

    def reset(self) -> None:
        """Clear all indexed chunks and reset the BM25 index."""

        self._chunks.clear()
        self._tokenized_documents.clear()
        self._bm25 = None

    @staticmethod
    def tokenize(text: str) -> list[str]:
        """Normalize text and extract alphanumeric tokens."""

        if not isinstance(text, str):
            raise BM25RetrieverError("Text to tokenize must be a string.")

        return re.findall(r"\b[a-z0-9]+\b", text.lower())

    @staticmethod
    def _validate_chunk(chunk: dict[str, Any]) -> None:
        """Validate the minimum chunk fields required for indexing."""

        if not isinstance(chunk, dict):
            raise BM25RetrieverError("Each chunk must be a dictionary.")

        required_fields = [
            "chunk_id",
            "doc_id",
            "content",
            "sensitivity",
            "allowed_roles",
        ]

        missing_fields = [
            field
            for field in required_fields
            if field not in chunk
        ]

        if missing_fields:
            raise BM25RetrieverError(
                f"Chunk is missing required fields: {missing_fields}"
            )

        if (
            not isinstance(chunk["chunk_id"], str)
            or not chunk["chunk_id"].strip()
        ):
            raise BM25RetrieverError(
                "chunk_id must be a non-empty string."
            )

        if (
            not isinstance(chunk["content"], str)
            or not chunk["content"].strip()
        ):
            raise BM25RetrieverError(
                "Chunk content must be a non-empty string."
            )

        if (
            not isinstance(chunk["doc_id"], str)
            or not chunk["doc_id"].strip()
        ):
            raise BM25RetrieverError(
                "doc_id must be a non-empty string."
            )

    @classmethod
    def _prepare_chunk(
        cls,
        chunk: dict[str, Any],
    ) -> dict[str, Any]:
        """Validate and prepare a chunk with normalized access metadata."""

        cls._validate_chunk(chunk)

        try:
            access_rules = normalize_access_rules(
                {
                    "sensitivity": chunk["sensitivity"],
                    "allowed_roles": chunk["allowed_roles"],
                }
            )
        except Exception as exc:
            raise BM25RetrieverError(
                f"Invalid access rules for chunk "
                f"{chunk['chunk_id']}: {exc}"
            ) from exc

        prepared = dict(chunk)

        prepared["sensitivity"] = access_rules["sensitivity"]
        prepared["allowed_roles"] = access_rules["allowed_roles"]

        return prepared

    def add_chunks(
        self,
        chunks: Sequence[dict[str, Any]],
    ) -> int:
        """
        Add or update chunks in the BM25 index.

        Existing chunk IDs are updated rather than duplicated.
        """

        if not isinstance(chunks, (list, tuple)):
            raise BM25RetrieverError(
                "chunks must be a list or tuple."
            )

        if not chunks:
            return 0

        prepared_chunks = []
        seen_ids = set()

        for chunk in chunks:
            prepared = self._prepare_chunk(chunk)
            chunk_id = prepared["chunk_id"]

            if chunk_id in seen_ids:
                raise BM25RetrieverError(
                    f"Duplicate chunk ID in input: {chunk_id}"
                )

            seen_ids.add(chunk_id)
            prepared_chunks.append(prepared)

        # Prepare all changes before modifying the existing index.
        updated_chunks = dict(self._chunks)
        updated_tokens = dict(self._tokenized_documents)

        for chunk in prepared_chunks:
            chunk_id = chunk["chunk_id"]

            tokens = self.tokenize(chunk["content"])

            if not tokens:
                raise BM25RetrieverError(
                    f"Chunk {chunk_id} contains no searchable tokens."
                )

            updated_chunks[chunk_id] = chunk
            updated_tokens[chunk_id] = tokens

        self._chunks = updated_chunks
        self._tokenized_documents = updated_tokens

        self._rebuild_index()

        return len(prepared_chunks)

    def _rebuild_index(self) -> None:
        """Rebuild BM25 after document additions or updates."""

        if not self._tokenized_documents:
            self._bm25 = None
            return

        chunk_ids = list(self._tokenized_documents)

        corpus = [
            self._tokenized_documents[chunk_id]
            for chunk_id in chunk_ids
        ]

        self._bm25 = BM25Okapi(corpus)

    def search(
        self,
        query: str,
        user_role: str,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        """
        Search only chunks authorized for the requesting role.

        The BM25 scoring corpus is restricted to authorized documents,
        so unauthorized documents cannot influence the returned ranking.
        """

        if not isinstance(query, str) or not query.strip():
            raise BM25RetrieverError(
                "Search query must be a non-empty string."
            )

        if (
            isinstance(top_k, bool)
            or not isinstance(top_k, int)
            or top_k <= 0
        ):
            raise BM25RetrieverError(
                "top_k must be a positive integer."
            )

        if not isinstance(user_role, str) or not user_role.strip():
            raise BM25RetrieverError(
                "user_role must be a non-empty string."
            )

        try:
            build_access_filter(user_role)
        except Exception as exc:
            raise BM25RetrieverError(
                f"Invalid user_role: {exc}"
            ) from exc
        query_tokens = self.tokenize(query)

        if not query_tokens:
            raise BM25RetrieverError(
                "Search query contains no searchable tokens."
            )

        if not self._chunks:
            return []

        # Build a role-specific corpus before calculating BM25 scores.
        authorized_ids = [
            chunk_id
            for chunk_id, chunk in self._chunks.items()
            if user_role.strip().lower() in chunk["allowed_roles"]
        ]

        if not authorized_ids:
            return []

        authorized_corpus = [
            self._tokenized_documents[chunk_id]
            for chunk_id in authorized_ids
        ]

        try:
            role_specific_bm25 = BM25Okapi(authorized_corpus)

            scores = role_specific_bm25.get_scores(query_tokens)

        except Exception as exc:
            raise BM25RetrieverError(
                f"BM25 search failed: {exc}"
            ) from exc

        ranked_results = []

        for index, chunk_id in enumerate(authorized_ids):
            score = float(scores[index])

            # BM25 scores can be negative in small corpora.
            # Include a result whenever at least one query token
            # actually matches the document.
            document_tokens = set(
                self._tokenized_documents[chunk_id]
            )

            if not document_tokens.intersection(query_tokens):
                continue

            chunk = self._chunks[chunk_id]

            ranked_results.append(
                {
                    "chunk_id": chunk_id,
                    "content": chunk["content"],
                    "metadata": deepcopy(
                        {
                            key: value
                            for key, value in chunk.items()
                            if key not in {
                                "chunk_id",
                                "content",
                            }
                        }
                    ),
                    "score": score,
                }
            )

        ranked_results.sort(
            key=lambda result: result["score"],
            reverse=True,
        )

        return ranked_results[:top_k]

    def count(self) -> int:
        """Return the number of indexed chunks."""

        return len(self._chunks)
