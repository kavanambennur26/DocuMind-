
import math
import time
from typing import Any

import numpy as np


class RAGEvaluator:
    """
    Evaluate retrieval quality using labeled test questions.

    Supports:
      - Document-level relevance using relevant_sources.
      - Chunk-level relevance using relevant_chunk_ids.
      - Hit Rate@K.
      - Precision@K.
      - Recall@K.
      - Mean Reciprocal Rank.
      - Normalized Discounted Cumulative Gain.
      - Mean and P95 retrieval latency.

    Important:
      Document-level evaluation measures whether the correct
      document was retrieved, not whether the exact answer-bearing
      passage was retrieved.
    """

    def __init__(self, retriever):
        if retriever is None:
            raise ValueError("A retriever instance is required.")

        self.retriever = retriever

    @staticmethod
    def _validate_top_k(top_k: int) -> None:
        if (
            isinstance(top_k, bool)
            or not isinstance(top_k, int)
            or top_k < 1
        ):
            raise ValueError("top_k must be a positive integer.")

    @staticmethod
    def _document_relevance(
        document: dict[str, Any],
        relevant_sources: set[str],
    ) -> bool:

        source = document.get("source")

        return (
            isinstance(source, str)
            and source in relevant_sources
        )

    @staticmethod
    def _chunk_relevance(
        document: dict[str, Any],
        relevant_chunk_ids: set[str],
    ) -> bool:

        chunk_id = document.get("chunk_id")

        return (
            chunk_id is not None
            and str(chunk_id) in relevant_chunk_ids
        )

    @staticmethod
    def _calculate_ndcg(
        relevance: list[int],
        relevant_count: int,
    ) -> float:

        if relevant_count <= 0:
            return 0.0

        dcg = sum(
            value / math.log2(rank + 1)
            for rank, value in enumerate(
                relevance,
                start=1,
            )
        )

        ideal_count = min(
            relevant_count,
            len(relevance),
        )

        ideal_dcg = sum(
            1.0 / math.log2(rank + 1)
            for rank in range(1, ideal_count + 1)
        )

        return (
            dcg / ideal_dcg
            if ideal_dcg > 0
            else 0.0
        )

    def evaluate_question(
        self,
        question: str,
        relevant_sources: set[str] | None = None,
        top_k: int = 5,
        relevant_chunk_ids: set[str] | None = None,
    ) -> dict[str, Any]:

        self._validate_top_k(top_k)

        if not isinstance(question, str) or not question.strip():
            raise ValueError("Question cannot be empty.")

        relevant_sources = set(relevant_sources or set())

        relevant_chunk_ids = set(
            str(item)
            for item in (relevant_chunk_ids or set())
        )

        if not relevant_sources and not relevant_chunk_ids:
            raise ValueError(
                "Provide relevant_sources or relevant_chunk_ids."
            )

        start = time.perf_counter()

        results = self.retriever.search(
            question.strip(),
            top_k=top_k,
        )

        latency_ms = (
            time.perf_counter() - start
        ) * 1000

        if not isinstance(results, list):
            raise TypeError(
                "Retriever must return a list."
            )

        results = [
            result
            for result in results
            if isinstance(result, dict)
        ]

        if relevant_chunk_ids:
            relevance = [
                int(
                    self._chunk_relevance(
                        document,
                        relevant_chunk_ids,
                    )
                )
                for document in results
            ]

            total_relevant = len(relevant_chunk_ids)
            evaluation_level = "chunk"

        else:
            # Count unique relevant documents retrieved.
            retrieved_relevant_sources = {
                document.get("source")
                for document in results
                if self._document_relevance(
                    document,
                    relevant_sources,
                )
            }

            relevance = [
                int(
                    self._document_relevance(
                        document,
                        relevant_sources,
                    )
                )
                for document in results
            ]

            total_relevant = len(relevant_sources)
            evaluation_level = "document"

        hits = sum(relevance)

        hit_rate = float(hits > 0)

        precision = (
            hits / len(results)
            if results
            else 0.0
        )

        recall = (
            len(retrieved_relevant_sources) / total_relevant
            if evaluation_level == "document"
            and total_relevant > 0
            else (
                hits / total_relevant
                if total_relevant > 0
                else 0.0
            )
        ) if evaluation_level == "document" else (
            hits / total_relevant
            if total_relevant > 0
            else 0.0
        )

        reciprocal_rank = 0.0

        for rank, is_relevant in enumerate(
            relevance,
            start=1,
        ):
            if is_relevant:
                reciprocal_rank = 1.0 / rank
                break

        ndcg = self._calculate_ndcg(
            relevance,
            total_relevant,
        )

        return {
            "question": question,
            "evaluation_level": evaluation_level,
            "retrieved_count": len(results),
            "relevant_retrieved": hits,
            "relevant_total": total_relevant,
            "hit_rate": hit_rate,
            "precision": precision,
            "recall": recall,
            "reciprocal_rank": reciprocal_rank,
            "ndcg": ndcg,
            "latency_ms": round(latency_ms, 2),
        }

    def evaluate_dataset(
        self,
        test_cases: list[dict[str, Any]],
        top_k: int = 5,
    ) -> dict[str, Any]:

        self._validate_top_k(top_k)

        if not isinstance(test_cases, list) or not test_cases:
            raise ValueError(
                "Evaluation dataset cannot be empty."
            )

        results = []

        for index, case in enumerate(test_cases):

            if not isinstance(case, dict):
                raise TypeError(
                    f"Test case {index + 1} must be a dictionary."
                )

            if "question" not in case:
                raise ValueError(
                    f"Test case {index + 1} has no question."
                )

            results.append(
                self.evaluate_question(
                    question=case["question"],
                    relevant_sources=set(
                        case.get("relevant_sources", [])
                    ),
                    relevant_chunk_ids=set(
                        case.get("relevant_chunk_ids", [])
                    ),
                    top_k=top_k,
                )
            )

        metrics = {
            "hit_rate": float(
                np.mean([r["hit_rate"] for r in results])
            ),
            "precision": float(
                np.mean([r["precision"] for r in results])
            ),
            "recall": float(
                np.mean([r["recall"] for r in results])
            ),
            "mrr": float(
                np.mean([
                    r["reciprocal_rank"]
                    for r in results
                ])
            ),
            "ndcg": float(
                np.mean([r["ndcg"] for r in results])
            ),
            "mean_latency_ms": float(
                np.mean([
                    r["latency_ms"]
                    for r in results
                ])
            ),
            "p95_latency_ms": float(
                np.percentile(
                    [r["latency_ms"] for r in results],
                    95,
                )
            ),
            "evaluated_questions": len(results),
            "evaluation_level": (
                "chunk"
                if all(
                    r["evaluation_level"] == "chunk"
                    for r in results
                )
                else "document"
            ),
        }

        return {
            "metrics": metrics,
            "individual_results": results,
        }
