from pathlib import Path
from typing import Any, Sequence

import chromadb

from app.embeddings.embedding_model import embed_text, embed_texts
from app.security.access_control import (
    build_access_filter,
    normalize_access_rules,
)


class VectorStoreError(Exception):
    """Raised when vector storage or semantic retrieval fails."""


class VectorStore:
    """
    Persistent ChromaDB vector store with role-based access filtering.

    Unauthorized chunks are filtered by ChromaDB before their content
    is returned to the application.
    """

    COLLECTION_NAME = "company_documents"

    def __init__(
        self,
        persist_directory: str | Path | None = None,
        client: Any | None = None,
        collection_name: str = COLLECTION_NAME,
    ) -> None:
        if persist_directory is None:
            project_root = Path(__file__).resolve().parents[2]
            persist_directory = project_root / "storage" / "chroma"

        self.persist_directory = Path(persist_directory)
        self.collection_name = collection_name

        try:
            if client is None:
                self.persist_directory.mkdir(
                    parents=True,
                    exist_ok=True,
                )
                self.client = chromadb.PersistentClient(
                    path=str(self.persist_directory)
                )
            else:
                self.client = client

            self.collection = self.client.get_or_create_collection(
                name=collection_name,
                metadata={"hnsw:space": "cosine"},
            )

        except Exception as exc:
            raise VectorStoreError(
                f"Failed to initialize ChromaDB: {exc}"
            ) from exc

    def reset(self) -> None:
        """
        Delete and recreate the collection to remove stale chunks.
        """

        try:
            self.client.delete_collection(
                name=self.collection_name
            )

            self.collection = self.client.create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"},
            )

        except Exception as exc:
            raise VectorStoreError(
                f"Failed to reset ChromaDB collection: {exc}"
            ) from exc

    @staticmethod
    def _validate_chunk(chunk: dict[str, Any]) -> None:
        """Validate the fields required for vector storage."""

        required_fields = [
            "chunk_id",
            "doc_id",
            "title",
            "department",
            "file_name",
            "file_type",
            "source_path",
            "sensitivity",
            "allowed_roles",
            "heading_path",
            "section_title",
            "content_type",
            "chunk_index",
            "page_numbers",
            "content",
        ]

        if not isinstance(chunk, dict):
            raise VectorStoreError("Each chunk must be a dictionary.")

        missing_fields = [
            field
            for field in required_fields
            if field not in chunk
        ]

        if missing_fields:
            raise VectorStoreError(
                f"Chunk is missing required fields: {missing_fields}"
            )

        if not isinstance(chunk["chunk_id"], str) or not chunk["chunk_id"].strip():
            raise VectorStoreError("chunk_id must be a non-empty string.")

        string_fields = [
            "doc_id",
            "title",
            "department",
            "file_name",
            "file_type",
            "source_path",
            "section_title",
            "content_type",
        ]

        for field in string_fields:
            if (
                not isinstance(chunk[field], str)
                or not chunk[field].strip()
            ):
                raise VectorStoreError(
                    f"{field} must be a non-empty string."
                )


        if not isinstance(chunk["content"], str) or not chunk["content"].strip():
            raise VectorStoreError("Chunk content must be a non-empty string.")

        if not isinstance(chunk["allowed_roles"], list):
            raise VectorStoreError("allowed_roles must be a list.")

        if not isinstance(chunk["page_numbers"], list):
            raise VectorStoreError("page_numbers must be a list.")

        if any(
            isinstance(page, bool)
            or not isinstance(page, int)
            or page <= 0
            for page in chunk["page_numbers"]
        ):
            raise VectorStoreError(
                "page_numbers must contain positive integers."
            )

        if (
            isinstance(chunk["chunk_index"], bool)
            or not isinstance(chunk["chunk_index"], int)
            or chunk["chunk_index"] < 0
        ):
            raise VectorStoreError(
                "chunk_index must be a non-negative integer."
            )

        if not isinstance(chunk["heading_path"], str):
            raise VectorStoreError("heading_path must be a string.")

    @classmethod
    def _build_metadata(cls, chunk: dict[str, Any]) -> dict[str, Any]:
        """Build ChromaDB-compatible metadata and validate its ACL."""

        cls._validate_chunk(chunk)

        try:
            access_rules = normalize_access_rules(
                {
                    "sensitivity": chunk["sensitivity"],
                    "allowed_roles": chunk["allowed_roles"],
                }
            )
        except Exception as exc:
            raise VectorStoreError(
                f"Invalid access rules for chunk {chunk['chunk_id']}: {exc}"
            ) from exc

        allowed_roles = access_rules["allowed_roles"]

        # ChromaDB metadata lists must contain a value.
        # This sentinel ensures documents with no permitted roles
        # remain inaccessible to every real application role.
        if not allowed_roles:
            allowed_roles = ["__no_access__"]

        page_numbers = ",".join(
            str(page) for page in chunk["page_numbers"]
        )

        metadata = {
            "doc_id": chunk["doc_id"],
            "title": chunk["title"],
            "department": chunk["department"],
            "file_name": chunk["file_name"],
            "file_type": chunk["file_type"],
            "source_path": chunk["source_path"],
            "sensitivity": access_rules["sensitivity"],
            "allowed_roles": allowed_roles,
            "heading_path": chunk["heading_path"],
            "section_title": chunk["section_title"],
            "content_type": chunk["content_type"],
            "chunk_index": chunk["chunk_index"],
            "page_numbers": page_numbers,
        }

        return metadata

    def add_chunks(
        self,
        chunks: Sequence[dict[str, Any]],
    ) -> int:
        """
        Generate embeddings and insert or update document chunks.

        Returns the number of processed chunks.
        """

        if not isinstance(chunks, (list, tuple)):
            raise VectorStoreError("chunks must be a list or tuple.")

        if not chunks:
            return 0

        prepared_ids = []
        prepared_documents = []
        prepared_metadata = []

        seen_ids = set()

        for chunk in chunks:
            metadata = self._build_metadata(chunk)
            chunk_id = chunk["chunk_id"]

            if chunk_id in seen_ids:
                raise VectorStoreError(
                    f"Duplicate chunk ID in input: {chunk_id}"
                )

            seen_ids.add(chunk_id)

            prepared_ids.append(chunk_id)
            prepared_documents.append(chunk["content"])
            prepared_metadata.append(metadata)

        try:
            embeddings = embed_texts(prepared_documents)

            self.collection.upsert(
                ids=prepared_ids,
                embeddings=embeddings.tolist(),
                documents=prepared_documents,
                metadatas=prepared_metadata,
            )

        except Exception as exc:
            raise VectorStoreError(
                f"Failed to insert chunks into ChromaDB: {exc}"
            ) from exc

        return len(prepared_ids)

    def search(
        self,
        query: str,
        user_role: str,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        """
        Perform semantic search with access filtering inside ChromaDB.

        Only chunks authorized for user_role are returned.
        """

        if not isinstance(query, str) or not query.strip():
            raise VectorStoreError("Search query must be a non-empty string.")

        if (
            isinstance(top_k, bool)
            or not isinstance(top_k, int)
            or top_k <= 0
        ):
            raise VectorStoreError("top_k must be a positive integer.")

        try:
            # Build the access filter before querying ChromaDB.
            access_filter = build_access_filter(user_role)

            if self.collection.count() == 0:
                return []

            query_embedding = embed_text(query)

            results = self.collection.query(
                query_embeddings=[query_embedding.tolist()],
                n_results=top_k,
                where=access_filter,
                include=[
                    "documents",
                    "metadatas",
                    "distances",
                ],
            )

        except Exception as exc:
            raise VectorStoreError(
                f"Semantic search failed: {exc}"
            ) from exc


        try:
            ids = results["ids"][0]
            documents = results["documents"][0]
            metadatas = results["metadatas"][0]
            distances = results["distances"][0]

            if not all(
                isinstance(values, list)
                for values in (ids, documents, metadatas, distances)
            ):
                raise ValueError("Search result arrays must be lists.")

            if not (
                len(ids)
                == len(documents)
                == len(metadatas)
                == len(distances)
            ):
                raise ValueError("inconsistent result arrays")

        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise VectorStoreError(
                f"Invalid ChromaDB search results: {exc}"
            ) from exc

        retrieved_chunks = []


        for chunk_id, content, metadata, distance in zip(
            ids,
            documents,
            metadatas,
            distances,
        ):
            retrieved_chunks.append(
                {
                    "chunk_id": chunk_id,
                    "content": content,
                    "metadata": metadata,
                    "distance": distance,
                    "similarity_score": 1.0 - distance,
                }
            )

        return retrieved_chunks


    def get_all_chunks(self) -> list[dict[str, Any]]:
        """
        Export persisted chunks for internal index reconstruction.

        This method is intended for rebuilding the in-memory BM25 index.
        It must not be used to return unrestricted chunks to end users
        or pass them directly to the answer generator.
        """

        try:
            if self.collection.count() == 0:
                return []

            results = self.collection.get(
                include=["documents", "metadatas"],
            )

            chunk_ids = results.get("ids", [])
            documents = results.get("documents", [])
            metadatas = results.get("metadatas", [])

            if not (
                len(chunk_ids) == len(documents) == len(metadatas)
            ):
                raise VectorStoreError(
                    "Stored chunk records have inconsistent lengths."
                )

            chunks = []

            for chunk_id, content, metadata in zip(
                chunk_ids,
                documents,
                metadatas,
            ):

                if not isinstance(chunk_id, str) or not chunk_id.strip():
                    raise VectorStoreError(
                        "Stored chunk IDs must be non-empty strings."
                    )
                if not isinstance(metadata, dict):
                    raise VectorStoreError(
                        f"Invalid metadata for chunk {chunk_id}."
                    )
                if not isinstance(content, str) or not content.strip():
                    raise VectorStoreError(
                        f"Invalid content for chunk {chunk_id}."
                    )

                page_numbers_raw = metadata.get("page_numbers", "")

                if not isinstance(page_numbers_raw, str):
                    raise VectorStoreError(
                        f"Invalid page numbers for chunk {chunk_id}."
                    )

                try:
                    if page_numbers_raw:
                        page_segments = page_numbers_raw.split(",")

                        if any(not page.strip() for page in page_segments):
                            raise VectorStoreError(
                                f"Invalid page numbers for chunk {chunk_id}."
                            )

                        page_numbers = [
                            int(page.strip())
                            for page in page_segments
                        ]
                    else:
                        page_numbers = []

                except ValueError as exc:
                    raise VectorStoreError(
                        f"Invalid page numbers for chunk {chunk_id}."
                    ) from exc

                allowed_roles = metadata.get("allowed_roles", [])

                if allowed_roles == ["__no_access__"]:
                    allowed_roles = []

                chunk = {
                    "chunk_id": chunk_id,
                    "content": content,
                    **metadata,
                    "allowed_roles": allowed_roles,
                    "page_numbers": page_numbers,
                }

                self._build_metadata(chunk)
                chunks.append(chunk)

            return chunks

        except VectorStoreError:
            raise
        except Exception as exc:
            raise VectorStoreError(
                f"Failed to export stored chunks: {exc}"
            ) from exc



    def count(self) -> int:
        """Return the total number of stored chunks."""

        try:
            return self.collection.count()
        except Exception as exc:
            raise VectorStoreError(
                f"Failed to count stored chunks: {exc}"
            ) from exc
