
from typing import Any

from app.retrieval.bm25_retriever import (
    BM25Retriever,
    BM25RetrieverError,
)
from app.retrieval.vector_store import (
    VectorStore,
    VectorStoreError,
)


class HybridRetrieverError(Exception):
    """Raised when hybrid retrieval or result fusion fails."""


class HybridRetriever:
    """
    Combine semantic and keyword retrieval using Reciprocal Rank Fusion.

    Both underlying retrievers enforce role-based access independently
    before their results are included in the fusion process.
    """

    RRF_CONSTANT = 60
    DEFAULT_TOP_K = 5

    def __init__(
        self,
        vector_store: VectorStore,
        bm25_retriever: BM25Retriever,
    ) -> None:
        if vector_store is None:
            raise HybridRetrieverError(
                "vector_store must be provided."
            )

        if bm25_retriever is None:
            raise HybridRetrieverError(
                "bm25_retriever must be provided."
            )

        if not callable(getattr(vector_store, "search", None)):
            raise HybridRetrieverError(
                "vector_store must provide a search method."
            )

        if not callable(getattr(bm25_retriever, "search", None)):
            raise HybridRetrieverError(
                "bm25_retriever must provide a search method."
            )

        self.vector_store = vector_store
        self.bm25_retriever = bm25_retriever

    @staticmethod
    def _validate_search_arguments(
        query: str,
        user_role: str,
        top_k: int,
    ) -> None:
        """Validate the public search arguments."""

        if not isinstance(query, str) or not query.strip():
            raise HybridRetrieverError(
                "Search query must be a non-empty string."
            )

        if not isinstance(user_role, str) or not user_role.strip():
            raise HybridRetrieverError(
                "user_role must be a non-empty string."
            )

        if (
            isinstance(top_k, bool)
            or not isinstance(top_k, int)
            or top_k <= 0
        ):
            raise HybridRetrieverError(
                "top_k must be a positive integer."
            )

    @staticmethod
    def reciprocal_rank_fusion(
        semantic_results: list[dict[str, Any]],
        keyword_results: list[dict[str, Any]],
        rrf_constant: int = 60,
    ) -> list[dict[str, Any]]:
        """
        Merge ranked results using Reciprocal Rank Fusion.

        RRF uses rank positions rather than comparing raw semantic
        similarity and BM25 scores, which have different scales.
        """

        if not isinstance(semantic_results, list):
            raise HybridRetrieverError(
                "semantic_results must be a list."
            )

        if not isinstance(keyword_results, list):
            raise HybridRetrieverError(
                "keyword_results must be a list."
            )

        if (
            isinstance(rrf_constant, bool)
            or not isinstance(rrf_constant, int)
            or rrf_constant < 0
        ):
            raise HybridRetrieverError(
                "rrf_constant must be a non-negative integer."
            )

        fused: dict[str, dict[str, Any]] = {}

        result_sources = [
            ("semantic", semantic_results),
            ("keyword", keyword_results),
        ]

        for source_name, results in result_sources:
            seen_in_source = set()

            for rank, result in enumerate(results, start=1):
                if not isinstance(result, dict):
                    raise HybridRetrieverError(
                        f"{source_name} results must contain dictionaries."
                    )

                chunk_id = result.get("chunk_id")

                if (
                    not isinstance(chunk_id, str)
                    or not chunk_id.strip()
                ):
                    raise HybridRetrieverError(
                        f"{source_name} result has an invalid chunk_id."
                    )

                if chunk_id in seen_in_source:
                    raise HybridRetrieverError(
                        f"Duplicate chunk ID in {source_name} results: "
                        f"{chunk_id}"
                    )

                seen_in_source.add(chunk_id)

                if chunk_id not in fused:
                    fused[chunk_id] = {
                        "chunk_id": chunk_id,
                        "content": result.get("content"),
                        "metadata": dict(result.get("metadata") or {}),
                        "semantic_score": None,
                        "keyword_score": None,
                        "semantic_rank": None,
                        "keyword_rank": None,
                        "rrf_score": 0.0,
                    }

                item = fused[chunk_id]

                # Preserve the content and metadata from the first
                # occurrence, but fill missing values from the other
                # retriever if necessary.
                if not item["content"] and result.get("content"):
                    item["content"] = result["content"]

                if not item["metadata"] and result.get("metadata"):
                    item["metadata"] = dict(result["metadata"])

                item[f"{source_name}_rank"] = rank

                if source_name == "semantic":
                    item["semantic_score"] = result.get(
                        "similarity_score"
                    )
                else:
                    item["keyword_score"] = result.get("score")

                item["rrf_score"] += (
                    1.0 / (rrf_constant + rank)
                )

        ranked_results = list(fused.values())

        ranked_results.sort(
            key=lambda item: (
                item["rrf_score"],
                item["semantic_rank"] is not None,
                item["keyword_rank"] is not None,
            ),
            reverse=True,
        )

        return ranked_results

    def search(
        self,
        query: str,
        user_role: str,
        top_k: int = DEFAULT_TOP_K,
    ) -> list[dict[str, Any]]:
        """
        Perform permission-filtered semantic and keyword retrieval,
        then fuse the rankings using RRF.
        """

        self._validate_search_arguments(
            query=query,
            user_role=user_role,
            top_k=top_k,
        )

        # Retrieve enough candidates from both sources to produce
        # a useful fused top-K ranking.
        candidate_k = max(top_k, self.DEFAULT_TOP_K)

        try:
            semantic_results = self.vector_store.search(
                query=query,
                user_role=user_role,
                top_k=candidate_k,
            )

            keyword_results = self.bm25_retriever.search(
                query=query,
                user_role=user_role,
                top_k=candidate_k,
            )

            fused_results = self.reciprocal_rank_fusion(
                semantic_results=semantic_results,
                keyword_results=keyword_results,
                rrf_constant=self.RRF_CONSTANT,
            )

        except (VectorStoreError, BM25RetrieverError) as exc:
            raise HybridRetrieverError(
                f"Hybrid retrieval failed: {exc}"
            ) from exc
        except HybridRetrieverError:
            raise
        except Exception as exc:
            raise HybridRetrieverError(
                f"Unexpected hybrid retrieval failure: {exc}"
            ) from exc

        return fused_results[:top_k]
