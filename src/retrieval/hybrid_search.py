
import heapq
import math
import re
from typing import Any

from rank_bm25 import BM25Okapi

from src.retrieval.vector_store import DocumentVectorStore


STOP_WORDS = {
    "the", "a", "an", "and", "or", "but", "is", "are",
    "was", "were", "what", "which", "who", "when", "where",
    "why", "how", "does", "did", "do", "to", "of", "in",
    "on", "for", "with", "about", "me", "please", "tell",
    "show", "give", "explain", "describe", "document",
    "documents", "file", "files", "uploaded", "mentioned",
    "mention", "listed", "list", "can", "could", "would",
    "should", "you", "your", "their", "them", "this",
    "that", "these", "those", "from", "into", "using",
}

TOKEN_PATTERN = re.compile(r"[a-zA-Z0-9]+")


def tokenize(text: str) -> list[str]:
    """Convert text into normalized searchable tokens."""

    if not isinstance(text, str):
        return []

    return [
        token
        for token in TOKEN_PATTERN.findall(text.lower())
        if token not in STOP_WORDS and len(token) > 1
    ]


class HybridRetriever:
    """
    Hybrid retrieval using:
      1. FAISS semantic similarity.
      2. BM25 keyword relevance.
      3. Weighted Reciprocal Rank Fusion.
      4. Keyword coverage and phrase relevance.

    BM25 is cached and rebuilt only when refresh_bm25()
    is called after the indexed document collection changes.
    """

    def __init__(
        self,
        vector_store: DocumentVectorStore,
        rrf_k: int = 60,
    ):
        if not isinstance(vector_store, DocumentVectorStore):
            raise TypeError(
                "vector_store must be a DocumentVectorStore instance."
            )

        if (
            isinstance(rrf_k, bool)
            or not isinstance(rrf_k, int)
            or rrf_k <= 0
        ):
            raise ValueError("rrf_k must be a positive integer.")

        self.vector_store = vector_store
        self.rrf_k = rrf_k

        self.bm25: BM25Okapi | None = None
        self.bm25_documents: list[dict[str, Any]] = []
        self.last_diagnostics: dict[str, Any] = {}

        self.refresh_bm25()

    def refresh_bm25(self) -> None:
        """
        Rebuild the BM25 index from the current FAISS metadata.

        Call after adding or removing indexed documents.
        """

        documents = list(self.vector_store.documents)

        self.bm25_documents = [
            dict(document)
            for document in documents
            if isinstance(document, dict)
            and isinstance(document.get("text"), str)
            and document["text"].strip()
        ]

        tokenized_documents = [
            tokenize(document["text"])
            for document in self.bm25_documents
        ]

        if not tokenized_documents or not any(tokenized_documents):
            self.bm25 = None
            return

        self.bm25 = BM25Okapi(tokenized_documents)

    @staticmethod
    def _document_key(document: dict[str, Any]) -> str:
        """
        Generate a stable identity for a retrieved chunk.

        Prefer the existing chunk ID, with a metadata-based
        fallback for older indexed documents.
        """

        chunk_id = document.get("chunk_id")

        if chunk_id:
            return str(chunk_id)

        source = str(document.get("source") or "")
        page = str(document.get("page") or "")
        text = str(document.get("text") or "")

        return f"{source}|{page}|{text[:300]}"

    @staticmethod
    def _validate_weights(
        semantic_weight: float,
        keyword_weight: float,
    ) -> tuple[float, float]:

        for name, value in (
            ("semantic_weight", semantic_weight),
            ("keyword_weight", keyword_weight),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value < 0
            ):
                raise ValueError(
                    f"{name} must be a finite non-negative number."
                )

        semantic_weight = float(semantic_weight)
        keyword_weight = float(keyword_weight)

        if semantic_weight + keyword_weight <= 0:
            raise ValueError(
                "At least one retrieval weight must be positive."
            )

        return semantic_weight, keyword_weight

    @staticmethod
    def _keyword_relevance(
        query_tokens: set[str],
        document_text: str,
    ) -> float:
        """
        Calculate query-term coverage with a small exact-phrase bonus.

        This score supplements reciprocal-rank fusion; it does not
        replace semantic retrieval or act as a hard relevance filter.
        """

        if not query_tokens:
            return 0.0

        document_tokens = set(tokenize(document_text))

        if not document_tokens:
            return 0.0

        overlap = query_tokens.intersection(document_tokens)

        coverage = len(overlap) / len(query_tokens)

        return min(1.0, coverage)

    def _get_semantic_results(
        self,
        query: str,
        candidate_count: int,
    ) -> list[dict[str, Any]]:

        results = self.vector_store.search(
            query,
            top_k=candidate_count,
        )

        return [
            result
            for result in (results or [])
            if isinstance(result, dict)
            and isinstance(result.get("text"), str)
            and result["text"].strip()
        ]

    def _get_keyword_results(
        self,
        query: str,
        candidate_count: int,
    ) -> list[dict[str, Any]]:

        if self.bm25 is None or not self.bm25_documents:
            return []

        query_tokens = tokenize(query)

        if not query_tokens:
            return []

        scores = self.bm25.get_scores(query_tokens)

        if len(scores) != len(self.bm25_documents):
            raise RuntimeError(
                "BM25 scores do not match the indexed document collection."
            )

        # Select high-scoring candidates without sorting every result.
        candidate_count = min(
            candidate_count,
            len(scores),
        )

        indices = heapq.nlargest(
            candidate_count,
            range(len(scores)),
            key=scores.__getitem__,
        )

        results = []

        for index in indices:
            score = float(scores[index])

            if not math.isfinite(score) or score <= 0:
                continue

            results.append({
                **self.bm25_documents[index],
                "bm25_score": score,
            })

        return results

    def search(
        self,
        query: str,
        top_k: int = 5,
        semantic_weight: float = 1.0,
        keyword_weight: float = 1.0,
    ) -> list[dict[str, Any]]:
        """
        Retrieve relevant chunks using hybrid search.

        Semantic and keyword retrieval are independently executed.
        If one fails but the other succeeds, results are returned
        with an explicit diagnostic warning.
        """

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Query cannot be empty.")

        if (
            isinstance(top_k, bool)
            or not isinstance(top_k, int)
            or top_k < 1
        ):
            raise ValueError("top_k must be a positive integer.")

        semantic_weight, keyword_weight = self._validate_weights(
            semantic_weight,
            keyword_weight,
        )

        query = query.strip()

        if not self.vector_store.documents:
            self.last_diagnostics = {
                "status": "empty",
                "semantic_results": 0,
                "keyword_results": 0,
                "returned_results": 0,
                "warnings": [],
            }
            return []

        # Retrieve a wider candidate pool before final ranking.
        candidate_count = min(
            len(self.vector_store.documents),
            max(top_k * 8, 20),
        )

        semantic_results = []
        keyword_results = []
        warnings = []

        # Stage 1: Semantic retrieval.
        if semantic_weight > 0:
            try:
                semantic_results = self._get_semantic_results(
                    query,
                    candidate_count,
                )
            except Exception as exc:
                warnings.append(
                    f"Semantic retrieval failed: {exc}"
                )

        # Stage 2: Keyword retrieval.
        if keyword_weight > 0:
            try:
                keyword_results = self._get_keyword_results(
                    query,
                    candidate_count,
                )
            except Exception as exc:
                warnings.append(
                    f"Keyword retrieval failed: {exc}"
                )

        if not semantic_results and not keyword_results:
            if warnings:
                raise RuntimeError(
                    "Both retrieval methods failed or returned no "
                    "usable results. Details: " + "; ".join(warnings)
                )

            self.last_diagnostics = {
                "status": "no_results",
                "semantic_results": 0,
                "keyword_results": 0,
                "returned_results": 0,
                "warnings": [],
            }

            return []

        # Stage 3: Weighted Reciprocal Rank Fusion.
        fused: dict[str, dict[str, Any]] = {}

        retrieval_sources = (
            (
                semantic_weight,
                semantic_results,
                "semantic",
            ),
            (
                keyword_weight,
                keyword_results,
                "keyword",
            ),
        )

        for weight, results, method in retrieval_sources:
            if weight <= 0:
                continue

            for rank, document in enumerate(results, start=1):
                key = self._document_key(document)

                if key not in fused:
                    fused[key] = {
                        **document,
                        "rrf_score": 0.0,
                        "retrieval_methods": [],
                        "semantic_rank": None,
                        "keyword_rank": None,
                    }

                item = fused[key]

                item["rrf_score"] += (
                    weight / (self.rrf_k + rank)
                )

                if method not in item["retrieval_methods"]:
                    item["retrieval_methods"].append(method)

                if method == "semantic":
                    item["semantic_rank"] = rank

                    # Preserve the actual FAISS similarity score.
                    if "score" in document:
                        item["score"] = document["score"]

                elif method == "keyword":
                    item["keyword_rank"] = rank
                    item["bm25_score"] = document.get(
                        "bm25_score",
                        0.0,
                    )

                # Ensure document content and source metadata survive
                # when the same chunk is returned by both methods.
                for field in (
                    "text",
                    "source",
                    "page",
                    "file_type",
                    "chunk_id",
                    "chunk_index",
                ):
                    if (
                        not item.get(field)
                        and document.get(field) is not None
                    ):
                        item[field] = document[field]

        # Stage 4: Supplement fusion with keyword coverage.
        query_tokens = set(tokenize(query))

        ranked_results = list(fused.values())

        for document in ranked_results:
            relevance = self._keyword_relevance(
                query_tokens,
                str(document.get("text") or ""),
            )

            document["keyword_overlap"] = relevance

            # RRF remains the primary ranking signal.
            # The smaller lexical bonus helps exact terminology
            # without overwhelming semantic relevance.
            document["combined_score"] = (
                document["rrf_score"]
                + 0.002 * relevance
            )

            document["retrieval_warning"] = (
                "; ".join(warnings) if warnings else None
            )

        ranked_results.sort(
            key=lambda item: item["combined_score"],
            reverse=True,
        )

        final_results = ranked_results[:top_k]

        self.last_diagnostics = {
            "status": (
                "degraded" if warnings else "success"
            ),
            "semantic_results": len(semantic_results),
            "keyword_results": len(keyword_results),
            "candidate_count": len(fused),
            "returned_results": len(final_results),
            "warnings": warnings,
        }

        return final_results

    @property
    def document_count(self) -> int:
        """Return the number of documents available to BM25."""
        return len(self.bm25_documents)
