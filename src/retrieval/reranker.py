
from typing import Any

from sentence_transformers import CrossEncoder


class DocumentReranker:
    """Rerank retrieved passages using a cross-encoder model."""

    def __init__(
        self,
        model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
    ):
        self.model_name = model_name
        self.model = None
        self.load_error = None

    def load(self) -> bool:
        """Load the reranker only when needed."""
        if self.model is not None:
            return True

        try:
            self.model = CrossEncoder(self.model_name)
            self.load_error = None
            return True
        except Exception as exc:
            self.load_error = str(exc)
            return False

    def rerank(
        self,
        query: str,
        documents: list[dict[str, Any]],
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        """Rerank retrieved documents by query-passage relevance."""
        if not query or not query.strip():
            raise ValueError("Query cannot be empty.")

        if top_k <= 0:
            raise ValueError("top_k must be positive.")

        if not documents:
            return []

        if not self.load():
            # Preserve the original retrieval ranking.
            return documents[:top_k]

        pairs = [
            (query, str(document.get("text", "")))
            for document in documents
        ]

        scores = self.model.predict(pairs)

        ranked = []

        for document, score in zip(documents, scores):
            item = dict(document)
            item["reranker_score"] = float(score)
            ranked.append(item)

        ranked.sort(
            key=lambda item: item["reranker_score"],
            reverse=True,
        )

        return ranked[:top_k]
