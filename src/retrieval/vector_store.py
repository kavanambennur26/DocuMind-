
import json
import os
from pathlib import Path
from typing import Any

import faiss
import numpy as np

from config.settings import VECTOR_STORE_DIR
from src.ingestion.embeddings import embed_documents, embed_query


class DocumentVectorStore:
    """
    Persistent FAISS vector store for document chunks.

    Features:
    - Normalized cosine-similarity-compatible embeddings.
    - Persistent FAISS storage and document metadata.
    - Input and index validation.
    - Safe temporary-file persistence.
    - Existing index compatibility.
    - Efficient top-k similarity search.
    """

    def __init__(self, store_name: str = "documind"):
        if not isinstance(store_name, str) or not store_name.strip():
            raise ValueError("Store name cannot be empty.")

        if Path(store_name).name != store_name:
            raise ValueError("Store name must be a directory name.")

        self.store_dir = VECTOR_STORE_DIR / store_name
        self.index_path = self.store_dir / "index.faiss"
        self.metadata_path = self.store_dir / "metadata.json"

        self.store_dir.mkdir(parents=True, exist_ok=True)

        self.index: faiss.Index | None = None
        self.documents: list[dict[str, Any]] = []

        if self.index_path.exists() and self.metadata_path.exists():
            self.load()
        elif self.index_path.exists() or self.metadata_path.exists():
            raise RuntimeError(
                "Incomplete vector store detected. "
                "The FAISS index and metadata must both exist. "
                "Existing files have not been deleted."
            )

    @staticmethod
    def _validate_document(
        document: dict[str, Any],
    ) -> dict[str, Any]:
        """Validate and normalize document metadata."""

        if not isinstance(document, dict):
            raise TypeError("Each document chunk must be a dictionary.")

        text = document.get("text")

        if not isinstance(text, str) or not text.strip():
            raise ValueError("Document chunk text cannot be empty.")

        source = document.get("source")

        if source is not None and not isinstance(source, str):
            raise TypeError("Document source must be a string.")

        page = document.get("page")

        if (
            page is not None
            and (
                isinstance(page, bool)
                or not isinstance(page, int)
                or page < 1
            )
        ):
            raise ValueError("Document page must be a positive integer or None.")

        return dict(document)

    @staticmethod
    def _validate_vectors(
        vectors: np.ndarray,
        expected_count: int,
    ) -> np.ndarray:
        """Validate vectors before FAISS indexing."""

        vectors = np.asarray(vectors, dtype=np.float32)

        if vectors.ndim != 2:
            raise ValueError("Embedding vectors must be two-dimensional.")

        if vectors.shape[0] != expected_count:
            raise ValueError("Embedding count does not match document count.")

        if vectors.shape[1] <= 0:
            raise ValueError("Embedding dimension must be positive.")

        if not np.isfinite(vectors).all():
            raise ValueError("Embeddings contain NaN or infinite values.")

        norms = np.linalg.norm(vectors, axis=1)

        if np.any(norms <= 0):
            raise ValueError("Embeddings contain zero-length vectors.")

        vectors = vectors / norms[:, np.newaxis]

        return np.ascontiguousarray(vectors, dtype=np.float32)

    def add_documents(
        self,
        chunks: list[dict[str, Any]],
    ) -> int:
        """
        Generate embeddings and add document chunks to FAISS.

        Existing indexed documents are retained.
        """
        if not isinstance(chunks, list):
            raise TypeError("Chunks must be provided as a list.")

        if not chunks:
            return 0

        valid_chunks = [
            self._validate_document(chunk)
            for chunk in chunks
        ]

        valid_texts = [
            chunk["text"].strip()
            for chunk in valid_chunks
        ]

        vectors = self._validate_vectors(
            embed_documents(valid_texts),
            expected_count=len(valid_texts),
        )

        if self.index is not None and vectors.shape[1] != self.index.d:
            raise ValueError(
                f"Embedding dimension mismatch: "
                f"index={self.index.d}, new_vectors={vectors.shape[1]}. "
                "The existing index has not been modified."
            )

        if self.index is None:
            new_index = faiss.IndexFlatIP(vectors.shape[1])
        else:
            new_index = self.index

        previous_count = (
            0 if self.index is None else int(self.index.ntotal)
        )

        previous_document_count = len(self.documents)

        try:
            new_index.add(vectors)

            self.index = new_index
            self.documents.extend(valid_chunks)

            self.save()

        except Exception:
            # Restore the in-memory index and metadata if persistence fails.
            if new_index.ntotal > previous_count:
                ids = np.arange(
                    previous_count,
                    int(new_index.ntotal),
                    dtype=np.int64,
                )
                new_index.remove_ids(ids)

            self.documents = self.documents[
                :previous_document_count
            ]

            if previous_count == 0:
                self.index = None

            raise

        return len(valid_chunks)

    def search(
        self,
        query: str,
        top_k: int = 5,
        min_score: float = -1.0,
        source_filter: str | None = None,
    ) -> list[dict[str, Any]]:
        """
        Retrieve similar document chunks.

        When source_filter is provided, search only chunks belonging
        to that exact source. Existing unfiltered search is preserved.
        """
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query cannot be empty.")

        if (
            isinstance(top_k, bool)
            or not isinstance(top_k, int)
            or top_k < 1
        ):
            raise ValueError("top_k must be a positive integer.")

        if (
            isinstance(min_score, bool)
            or not isinstance(min_score, (int, float))
            or not np.isfinite(min_score)
        ):
            raise ValueError("min_score must be a finite number.")

        if source_filter is not None:
            if (
                not isinstance(source_filter, str)
                or not source_filter.strip()
            ):
                raise ValueError("source_filter must be a non-empty string.")

        if self.index is None or self.index.ntotal == 0:
            return []

        if self.index.ntotal != len(self.documents):
            raise RuntimeError(
                "FAISS index and document metadata are inconsistent."
            )

        query_vector = self._validate_vectors(
            embed_query(query),
            expected_count=1,
        )

        if query_vector.shape[1] != self.index.d:
            raise ValueError(
                "Query embedding dimension does not match FAISS index."
            )

        if source_filter is None:
            search_count = min(
                top_k,
                int(self.index.ntotal),
            )
            scores, indices = self.index.search(
                query_vector,
                search_count,
            )
        else:
            matching_positions = [
                position
                for position, document in enumerate(self.documents)
                if document.get("source") == source_filter
            ]

            if not matching_positions:
                return []

            # Reconstruct only the selected source's vectors.
            source_vectors = np.vstack([
                self.index.reconstruct(position)
                for position in matching_positions
            ]).astype(np.float32)

            source_index = faiss.IndexFlatIP(self.index.d)
            source_index.add(source_vectors)

            scores, local_indices = source_index.search(
                query_vector,
                min(top_k, len(matching_positions)),
            )

            indices = np.array([
                [
                    matching_positions[int(position)]
                    if int(position) >= 0
                    else -1
                    for position in row
                ]
                for row in local_indices
            ])

        results = []

        for score, index_position in zip(scores[0], indices[0]):
            position = int(index_position)

            if position < 0:
                continue

            similarity = float(score)

            if not np.isfinite(similarity):
                continue

            if similarity < min_score:
                continue

            result = dict(self.documents[position])
            result["score"] = similarity
            results.append(result)

        return results


    def save(self) -> None:
        """
        Persist FAISS index and metadata using temporary files.

        Temporary files are completely written before replacing
        the existing files.
        """
        if self.index is None:
            if self.documents:
                raise RuntimeError(
                    "Cannot save metadata without a FAISS index."
                )
            return

        if self.index.ntotal != len(self.documents):
            raise RuntimeError(
                "Cannot save inconsistent FAISS index and metadata."
            )

        self.store_dir.mkdir(parents=True, exist_ok=True)

        temporary_index = self.store_dir / "index.faiss.tmp"
        temporary_metadata = self.store_dir / "metadata.json.tmp"

        try:
            faiss.write_index(
                self.index,
                str(temporary_index),
            )

            temporary_metadata.write_text(
                json.dumps(
                    self.documents,
                    ensure_ascii=False,
                    allow_nan=False,
                    separators=(",", ":"),
                ),
                encoding="utf-8",
            )

            # Replace the persisted files only after both temporary
            # files have been written successfully.
            os.replace(
                temporary_index,
                self.index_path,
            )

            os.replace(
                temporary_metadata,
                self.metadata_path,
            )

        finally:
            for path in (temporary_index, temporary_metadata):
                if path.exists():
                    path.unlink()

    def load(self) -> None:
        """
        Load and validate an existing FAISS index and metadata.

        The currently loaded state is changed only after validation.
        """
        if not self.index_path.exists() or not self.metadata_path.exists():
            raise FileNotFoundError(
                "FAISS index or metadata file is missing."
            )

        loaded_index = faiss.read_index(str(self.index_path))

        loaded_documents = json.loads(
            self.metadata_path.read_text(encoding="utf-8")
        )

        if not isinstance(loaded_documents, list):
            raise ValueError(
                "Vector store metadata must contain a list."
            )

        if loaded_index.d <= 0:
            raise ValueError(
                "FAISS index has an invalid embedding dimension."
            )

        if loaded_index.ntotal != len(loaded_documents):
            raise ValueError(
                "FAISS index and metadata are inconsistent."
            )

        if not isinstance(loaded_index, faiss.IndexFlatIP):
            raise ValueError(
                "Unsupported FAISS index type. "
                "Expected IndexFlatIP."
            )

        validated_documents = [
            self._validate_document(document)
            for document in loaded_documents
        ]

        self.index = loaded_index
        self.documents = validated_documents

    def delete_document(self, source: str) -> int:
        """
        Delete all indexed chunks belonging to one document source.

        Rebuilds the FAISS index using the remaining document vectors.
        Returns the number of deleted chunks.
        """
        if not isinstance(source, str) or not source.strip():
            raise ValueError("Document source must be a non-empty string.")

        if self.index is None or not self.documents:
            return 0

        matching_positions = [
            position
            for position, document in enumerate(self.documents)
            if document.get("source") == source
        ]

        if not matching_positions:
            return 0

        remaining_positions = [
            position
            for position in range(len(self.documents))
            if position not in set(matching_positions)
        ]

        remaining_documents = [
            self.documents[position]
            for position in remaining_positions
        ]

        if remaining_positions:
            remaining_vectors = np.vstack([
                self.index.reconstruct(position)
                for position in remaining_positions
            ]).astype(np.float32)

            new_index = faiss.IndexFlatIP(self.index.d)
            new_index.add(remaining_vectors)
        else:
            new_index = None

        previous_index = self.index
        previous_documents = self.documents

        try:
            self.index = new_index
            self.documents = remaining_documents

            if self.index is None:
                self.clear()
            else:
                self.save()

        except Exception:
            self.index = previous_index
            self.documents = previous_documents
            raise

        return len(matching_positions)


    def clear(self) -> None:
        """
        Remove all indexed documents and persisted vector data.
        """
        self.index = None
        self.documents = []

        for path in (
            self.index_path,
            self.metadata_path,
            self.store_dir / "index.faiss.tmp",
            self.store_dir / "metadata.json.tmp",
        ):
            if path.exists():
                path.unlink()

    @property
    def count(self) -> int:
        """Return the number of indexed document chunks."""
        return (
            0
            if self.index is None
            else int(self.index.ntotal)
        )

    @property
    def dimension(self) -> int | None:
        """Return the current FAISS embedding dimension."""
        return (
            None
            if self.index is None
            else int(self.index.d)
        )
