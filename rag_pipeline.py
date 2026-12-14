import json
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app.chunking.structure_aware_chunker import chunk_document
from app.generation.answer_generator import AnswerGenerator
from app.generation.qa_engine import QAEngine
from app.ingestion.document_loader import (
    MANIFEST_PATH,
    PROJECT_ROOT,
    load_document,
)
from app.retrieval.bm25_retriever import BM25Retriever
from app.retrieval.hybrid_retriever import HybridRetriever
from app.retrieval.vector_store import VectorStore
from app.security.access_control import build_access_filter


class RAGPipelineError(Exception):
    """Raised when the main RAG pipeline encounters an error."""


class RAGPipeline:
    """
    Main application interface for the company-document RAG system.

    Responsibilities:
        - Load registered documents.
        - Create structure-aware chunks.
        - Rebuild semantic and keyword indexes.
        - Execute permission-filtered question answering.
        - Extract source citations.
        - Save one JSON trace per question.
    """

    DEFAULT_TOP_K = 5
    DEFAULT_TRACE_DIRECTORY = PROJECT_ROOT / "traces"

    def __init__(
        self,
        vector_store: Any | None = None,
        bm25_retriever: Any | None = None,
        answer_generator: Any | None = None,
        trace_directory: str | Path | None = None,
        top_k: int = DEFAULT_TOP_K,
    ) -> None:
        if (
            isinstance(top_k, bool)
            or not isinstance(top_k, int)
            or top_k <= 0
        ):
            raise RAGPipelineError(
                "top_k must be a positive integer."
            )

        self.vector_store = (
            vector_store if vector_store is not None else VectorStore()
        )

        self.bm25_retriever = (
            bm25_retriever
            if bm25_retriever is not None
            else BM25Retriever()
        )

        self.answer_generator = (
            answer_generator
            if answer_generator is not None
            else AnswerGenerator()
        )

        self.trace_directory = Path(
            trace_directory
            if trace_directory is not None
            else self.DEFAULT_TRACE_DIRECTORY
        )

        self.top_k = top_k

        try:
            if (
                self.bm25_retriever.count() == 0
                and self.vector_store.count() > 0
            ):
                persisted_chunks = self.vector_store.get_all_chunks()

                restored_count = self.bm25_retriever.add_chunks(
                    persisted_chunks
                )

                if restored_count != self.vector_store.count():
                    raise RAGPipelineError(
                        "BM25 restoration count does not match "
                        "the persisted vector index."
                    )

        except Exception as exc:
            raise RAGPipelineError(
                f"Failed to restore the BM25 index: {exc}"
            ) from exc

        try:
            self.hybrid_retriever = HybridRetriever(
                vector_store=self.vector_store,
                bm25_retriever=self.bm25_retriever,
            )

            self.qa_engine = QAEngine(
                retriever=self.hybrid_retriever,
                answer_generator=self.answer_generator,
                top_k=self.top_k,
            )

        except Exception as exc:
            raise RAGPipelineError(
                f"Failed to initialize the RAG pipeline: {exc}"
            ) from exc

    # --------------------------------------------------
    # MANIFEST VALIDATION
    # --------------------------------------------------

    @staticmethod
    def _load_manifest() -> list[dict[str, Any]]:
        """Read and validate the registered document manifest."""

        try:
            manifest = json.loads(
                MANIFEST_PATH.read_text(encoding="utf-8")
            )

        except FileNotFoundError as exc:
            raise RAGPipelineError(
                f"Document manifest not found: {MANIFEST_PATH}"
            ) from exc

        except json.JSONDecodeError as exc:
            raise RAGPipelineError(
                "Document manifest contains invalid JSON."
            ) from exc

        except OSError as exc:
            raise RAGPipelineError(
                f"Could not read document manifest: {exc}"
            ) from exc

        if not isinstance(manifest, dict):
            raise RAGPipelineError(
                "Document manifest must contain a JSON object."
            )

        documents = manifest.get("documents")

        if not isinstance(documents, list):
            raise RAGPipelineError(
                "Manifest 'documents' must be a list."
            )

        registered_names = set()

        for index, entry in enumerate(documents):
            if not isinstance(entry, dict):
                raise RAGPipelineError(
                    f"Manifest entry {index} must be an object."
                )

            file_name = entry.get("file_name")

            if (
                not isinstance(file_name, str)
                or not file_name.strip()
                or Path(file_name).name != file_name
            ):
                raise RAGPipelineError(
                    f"Invalid file_name in manifest entry {index}."
                )

            normalized_name = file_name.casefold()

            if normalized_name in registered_names:
                raise RAGPipelineError(
                    f"Duplicate registered filename: {file_name}"
                )

            registered_names.add(normalized_name)

        return documents

    # --------------------------------------------------
    # DOCUMENT INGESTION
    # --------------------------------------------------

    def ingest_documents(self) -> int:
        """
        Load and index every document registered in the manifest.

        All documents are prepared and validated before existing
        indexes are cleared.

        Returns:
            Total number of indexed chunks.
        """

        manifest_documents = self._load_manifest()

        all_chunks = []
        seen_chunk_ids = set()

        try:
            # Prepare the complete corpus before modifying indexes.
            for entry in manifest_documents:
                file_name = entry["file_name"]

                document = load_document(file_name)
                document_chunks = chunk_document(document)

                for chunk in document_chunks:
                    chunk_id = chunk.get("chunk_id")

                    if not isinstance(chunk_id, str) or not chunk_id.strip():
                        raise RAGPipelineError(
                            f"Invalid chunk ID in {file_name}."
                        )

                    if chunk_id in seen_chunk_ids:
                        raise RAGPipelineError(
                            f"Duplicate chunk ID detected: {chunk_id}"
                        )

                    seen_chunk_ids.add(chunk_id)

                    # Validate the chunk against both indexing contracts
                    # before clearing either existing index.
                    self.vector_store._build_metadata(chunk)
                    self.bm25_retriever._prepare_chunk(chunk)

                    all_chunks.append(chunk)

            # Both indexes must represent the same corpus.
            self.vector_store.reset()
            self.bm25_retriever.reset()

            if not all_chunks:
                return 0

            vector_count = self.vector_store.add_chunks(all_chunks)
            bm25_count = self.bm25_retriever.add_chunks(all_chunks)

            if vector_count != len(all_chunks):
                raise RAGPipelineError(
                    "Vector index count does not match the prepared corpus."
                )

            if bm25_count != len(all_chunks):
                raise RAGPipelineError(
                    "BM25 index count does not match the prepared corpus."
                )

            return len(all_chunks)

        except RAGPipelineError:
            raise

        except Exception as exc:
            raise RAGPipelineError(
                f"Document ingestion failed: {exc}"
            ) from exc

    def ingest_document(self, file_path: str | Path) -> int:
        """
        Ingest one registered document by rebuilding the full corpus.

        Rebuilding avoids leaving stale chunks from older versions
        of the document in either retrieval index.
        """

        if not isinstance(file_path, (str, Path)):
            raise RAGPipelineError(
                "file_path must be a string or Path."
            )

        requested_name = Path(file_path).name

        if not requested_name:
            raise RAGPipelineError(
                "A valid document filename must be provided."
            )

        manifest_documents = self._load_manifest()

        registered_names = {
            entry["file_name"].casefold()
            for entry in manifest_documents
        }

        if requested_name.casefold() not in registered_names:
            raise RAGPipelineError(
                f"Document is not registered: {requested_name}"
            )

        return self.ingest_documents()

    # --------------------------------------------------
    # SOURCE EXTRACTION
    # --------------------------------------------------

    @staticmethod
    def _extract_sources(
        retrieved_chunks: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Extract unique source references from retrieved chunks."""

        sources = []
        seen_chunks = set()

        for chunk in retrieved_chunks:
            metadata = chunk["metadata"]
            chunk_id = chunk["chunk_id"]

            if chunk_id in seen_chunks:
                continue

            seen_chunks.add(chunk_id)

            raw_pages = metadata.get("page_numbers", [])

            if isinstance(raw_pages, str):
                page_numbers = [
                    int(page.strip())
                    for page in raw_pages.split(",")
                    if page.strip()
                ]
            elif isinstance(raw_pages, list):
                page_numbers = raw_pages
            else:
                page_numbers = []

            sources.append(
                {
                    "doc_id": metadata["doc_id"],
                    "title": metadata.get("title"),
                    "file_name": metadata.get("file_name"),
                    "source_path": metadata.get("source_path"),
                    "chunk_id": chunk_id,
                    "heading_path": metadata.get("heading_path", ""),
                    "page_numbers": sorted(set(page_numbers)),
                }
            )

        return sources

    @staticmethod
    def _extract_citations(answer: str) -> list[dict[str, str]]:
        """Extract document and chunk IDs from generated citations."""

        pattern = re.compile(
            r"\[Source:\s*([^,\]]+),\s*Chunk:\s*([^\]]+)\]"
        )

        citations = []
        seen = set()

        for match in pattern.finditer(answer):
            doc_id = match.group(1).strip()
            chunk_id = match.group(2).strip()
            citation = (doc_id, chunk_id)

            if citation in seen:
                continue

            seen.add(citation)

            citations.append(
                {
                    "doc_id": doc_id,
                    "chunk_id": chunk_id,
                }
            )

        return citations

    # --------------------------------------------------
    # TRACE LOGGING
    # --------------------------------------------------
    @staticmethod
    def _validate_citations(
        citations: list[dict[str, str]],
        retrieved_chunks: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Separate citations that refer to chunks actually retrieved."""

        retrieved_sources = {
            (
                chunk["metadata"]["doc_id"],
                chunk["chunk_id"],
            )
            for chunk in retrieved_chunks
        }

        validated_citations = []

        for citation in citations:
            reference = (
                citation["doc_id"],
                citation["chunk_id"],
            )

            validated_citations.append(
                {
                    **citation,
                    "valid": reference in retrieved_sources,
                }
            )

        return validated_citations

    def _save_trace(self, trace: dict[str, Any]) -> Path:
        """Write a trace atomically as a JSON file."""

        try:
            self.trace_directory.mkdir(
                parents=True,
                exist_ok=True,
            )

            trace_path = (
                self.trace_directory
                / f"{trace['trace_id']}.json"
            )

            temporary_path = trace_path.with_suffix(".tmp")

            temporary_path.write_text(
                json.dumps(
                    trace,
                    indent=2,
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

            temporary_path.replace(trace_path)

            return trace_path

        except OSError as exc:
            raise RAGPipelineError(
                f"Failed to save answer trace: {exc}"
            ) from exc

    # --------------------------------------------------
    # QUESTION ANSWERING
    # --------------------------------------------------

    def ask(
        self,
        question: str,
        user_role: str,
    ) -> dict[str, Any]:
        """
        Answer a question using permission-filtered hybrid retrieval.

        Returns:
            Dictionary containing:
                answer
                sources
                trace_id
                stage_latencies_ms
        """

        trace_id = uuid.uuid4().hex
        timestamp = datetime.now(timezone.utc).isoformat()

        try:

            if not isinstance(user_role, str) or not user_role.strip():
                 raise RAGPipelineError(
                    "user_role must be a non-empty string."
                )

            normalized_role = user_role.strip().lower()
            access_filter = build_access_filter(normalized_role)

            details = self.qa_engine.ask_with_details(
                question=question,
                user_role=normalized_role,
            )

            answer = details["answer"]
            retrieved_chunks = details["retrieved_chunks"]

            sources = (
                    []
                    if answer.strip() == "I don't have enough information to answer that."
                    else self._extract_sources(retrieved_chunks)
            )
            citations = self._extract_citations(answer)
            citations = self._validate_citations(
                citations,
                retrieved_chunks,
            )

            trace = {
                "trace_id": trace_id,
                "timestamp": timestamp,
                "status": "success",
                "question": question,
                "user_role": normalized_role,
                "filters": access_filter,
                "retrieved_chunks": retrieved_chunks,
                "prompt": details["prompt"],
                "answer": answer,
                "citations": citations,
                "stage_latencies_ms": details["stage_latencies_ms"],
            }

            trace_path = self._save_trace(trace)

            return {
                "answer": answer,
                "sources": sources,
                "trace_id": trace_id,
                "stage_latencies_ms": details["stage_latencies_ms"],
                "trace_path": str(trace_path),
            }

        except Exception as exc:
            if isinstance(exc, RAGPipelineError):
                raise

            raise RAGPipelineError(
                f"Question answering failed. Trace ID: {trace_id}. "
                f"Reason: {exc}"
            ) from exc

    # --------------------------------------------------
    # INDEX STATISTICS
    # --------------------------------------------------

    def get_index_stats(self) -> dict[str, int]:
        """Return indexing statistics for administrative use."""

        try:
            return {
                "vector_chunks": self.vector_store.count(),
                "bm25_chunks": self.bm25_retriever.count(),
            }

        except Exception as exc:
            raise RAGPipelineError(
                f"Could not retrieve index statistics: {exc}"
            ) from exc
