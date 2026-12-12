
import re
import time
from typing import Any

from config.settings import TOP_K, MAX_CONVERSATION_TURNS
from src.retrieval.hybrid_search import HybridRetriever
from src.retrieval.reranker import DocumentReranker
from src.generation.llm import (
    LLMGenerator,
    OUT_OF_SCOPE_MESSAGE,
)


class RAGPipeline:
    """
    General-purpose conversational Retrieval-Augmented Generation.

    Features:
      - Hybrid semantic and keyword retrieval.
      - Optional document reranking.
      - Context-aware follow-up questions.
      - Evidence-grounded LLM generation.
      - Document and page citations.
      - Bounded conversation history.
      - Retrieval and generation diagnostics.
      - Explicit offline fallback reporting.

    Documents are indexed dynamically. The system is not
    fine-tuned on any particular uploaded document.
    """

    FOLLOW_UP_PATTERN = re.compile(
        r"\b("
        r"it|its|they|them|their|this|that|these|those|"
        r"he|she|his|her|"
        r"first|second|third|fourth|fifth|"
        r"above|previous|former|latter|"
        r"also|instead|more|another|"
        r"elaborate|continue|expand|"
        r"explain further|what about|"
        r"how about|why is that|"
        r"what does it|what do they|"
        r"explain them"
        r")\b",
        re.IGNORECASE,
    )

    ORDINAL_MAP = {
        "first": "1",
        "1st": "1",
        "second": "2",
        "2nd": "2",
        "third": "3",
        "3rd": "3",
        "fourth": "4",
        "4th": "4",
        "fifth": "5",
        "5th": "5",
    }

    QUERY_TYPO_CORRECTIONS = {
        "diffrence": "difference",
        "diffrences": "differences",
        "differnce": "difference",
        "differnces": "differences",
        "comparision": "comparison",
        "comparsion": "comparison",
    }

    def __init__(
        self,
        retriever: HybridRetriever,
        generator: LLMGenerator | None = None,
        reranker: DocumentReranker | None = None,
        top_k: int = TOP_K,
        use_reranker: bool = True,
    ):
        if not isinstance(retriever, HybridRetriever):
            raise TypeError(
                "retriever must be a HybridRetriever instance."
            )

        if (
            isinstance(top_k, bool)
            or not isinstance(top_k, int)
            or top_k < 1
        ):
            raise ValueError(
                "top_k must be a positive integer."
            )

        self.retriever = retriever
        self.generator = generator or LLMGenerator()

        self.reranker = (
            reranker
            if reranker is not None
            else (
                DocumentReranker()
                if use_reranker
                else None
            )
        )

        self.top_k = top_k
        self.use_reranker = use_reranker

        self._conversations: dict[
            str, list[dict[str, Any]]
        ] = {}

        self.history: list[dict[str, str]] = []

    # ---------------------------------------------------------
    # Conversation management
    # ---------------------------------------------------------

    def _get_history(
        self,
        conversation_id: str,
    ) -> list[dict[str, Any]]:

        return self._conversations.setdefault(
            conversation_id,
            [],
        )

    def _get_follow_up_anchor(
        self,
        conversation_id: str,
    ) -> dict[str, Any] | None:

        history = self._get_history(conversation_id)

        for turn in reversed(history):
            if turn.get("evidence_supported"):
                return turn

        return None

    @classmethod
    def _is_follow_up(
        cls,
        question: str,
    ) -> bool:

        return bool(
            cls.FOLLOW_UP_PATTERN.search(question)
        )

    def _build_contextual_question(
        self,
        question: str,
        conversation_id: str,
    ) -> str:

        if not self._is_follow_up(question):
            return question

        anchor = self._get_follow_up_anchor(
            conversation_id
        )

        if anchor is None:
            return question

        return (
            "CONVERSATION CONTEXT (not factual evidence):\n"
            f"Previous question: {anchor['question']}\n"
            f"Previous answer: {anchor['answer']}\n\n"
            "CURRENT QUESTION:\n"
            f"{question}\n\n"
            "Use conversation context only to resolve references. "
            "Answer using only the newly retrieved document evidence."
        )

    def _build_retrieval_query(
        self,
        question: str,
        conversation_id: str,
    ) -> str:

        normalized = self._normalize_retrieval_query(
            question
        )

        if not self._is_follow_up(question):
            return normalized

        anchor = self._get_follow_up_anchor(
            conversation_id
        )

        if anchor is None:
            return normalized

        previous_question = (
            self._normalize_retrieval_query(
                anchor["question"]
            )
        )

        return (
            f"{previous_question} "
            f"Current follow-up: {normalized}"
        )

    # ---------------------------------------------------------
    # Query normalization
    # ---------------------------------------------------------

    @classmethod
    def _normalize_retrieval_query(
        cls,
        query: str,
    ) -> str:

        normalized_words = []

        for word in re.findall(
            r"[a-zA-Z0-9]+",
            query.lower(),
        ):
            normalized_words.append(
                cls.QUERY_TYPO_CORRECTIONS.get(
                    word,
                    word,
                )
            )

        normalized = " ".join(
            normalized_words
        )

        for ordinal, number in cls.ORDINAL_MAP.items():
            normalized = re.sub(
                rf"\b{re.escape(ordinal)}\b",
                number,
                normalized,
                flags=re.IGNORECASE,
            )

        return normalized.strip()

    # ---------------------------------------------------------
    # Evidence and citations
    # ---------------------------------------------------------

    @staticmethod
    def _format_context(
        documents: list[dict[str, Any]],
    ) -> tuple[str, list[dict[str, Any]]]:

        context_parts = []
        citations = []
        seen_citations = set()

        for index, document in enumerate(
            documents,
            start=1,
        ):
            if not isinstance(document, dict):
                continue

            passage = str(
                document.get("text") or ""
            ).strip()

            if not passage:
                continue

            source = str(
                document.get("source")
                or "Unknown document"
            ).strip()

            page = document.get("page")

            if page is not None:
                try:
                    page = int(page)

                    if page < 1:
                        page = None

                except (TypeError, ValueError):
                    page = None

            citation_key = (source, page)

            if citation_key not in seen_citations:
                citations.append({
                    "source": source,
                    "page": page,
                })

                seen_citations.add(citation_key)

            page_label = (
                f"Page {page}"
                if page is not None
                else "Page unavailable"
            )

            context_parts.append(
                f"[Evidence {index}]\n"
                f"Document: {source}\n"
                f"{page_label}\n"
                f"Passage:\n{passage}"
            )

        return (
            "\n\n---\n\n".join(context_parts),
            citations,
        )

    @staticmethod
    def _is_abstention(
        answer: str,
    ) -> bool:

        if not answer or not answer.strip():
            return True

        normalized = answer.lower().strip()

        abstention_phrases = (
            "i could not find sufficient information",
            "i couldn't find sufficient information",
            "there is insufficient information",
            "the provided documents do not contain",
            "the uploaded documents do not contain",
            "cannot determine from the provided documents",
            "cannot be determined from the provided evidence",
            "not enough information in the provided documents",
        )

        return any(
            phrase in normalized
            for phrase in abstention_phrases
        )

    # ---------------------------------------------------------
    # Retrieval
    # ---------------------------------------------------------

    def _retrieve(
        self,
        retrieval_query: str,
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:

        retrieved = self.retriever.search(
            retrieval_query,
            top_k=self.top_k,
        ) or []

        if not isinstance(retrieved, list):
            raise TypeError(
                "Retriever must return a list of documents."
            )

        retrieved = [
            document
            for document in retrieved
            if (
                isinstance(document, dict)
                and str(
                    document.get("text") or ""
                ).strip()
            )
        ]

        if self.use_reranker and retrieved:

            if self.reranker is None:
                raise RuntimeError(
                    "Reranking is enabled but no reranker is available."
                )

            reranked = self.reranker.rerank(
                retrieval_query,
                retrieved,
                top_k=self.top_k,
            )

            if reranked is not None:
                retrieved = [
                    document
                    for document in reranked
                    if (
                        isinstance(document, dict)
                        and str(
                            document.get("text") or ""
                        ).strip()
                    )
                ]

        diagnostics = getattr(
            self.retriever,
            "last_diagnostics",
            {},
        )

        return (
            retrieved,
            diagnostics
            if isinstance(diagnostics, dict)
            else {},
        )

    # ---------------------------------------------------------
    # Answer generation
    # ---------------------------------------------------------

    def ask(
        self,
        question: str,
        conversation_id: str = "default",
    ) -> dict[str, Any]:

        if (
            not isinstance(question, str)
            or not question.strip()
        ):
            raise ValueError(
                "Question cannot be empty."
            )

        if (
            not isinstance(conversation_id, str)
            or not conversation_id.strip()
        ):
            raise ValueError(
                "Conversation ID cannot be empty."
            )

        question = question.strip()
        conversation_id = conversation_id.strip()

        total_start = time.perf_counter()

        timings = {
            "retrieval_ms": 0.0,
            "context_ms": 0.0,
            "generation_ms": 0.0,
        }

        anchor = self._get_follow_up_anchor(
            conversation_id
        )

        used_conversation_history = (
            self._is_follow_up(question)
            and anchor is not None
        )

        retrieval_query = self._build_retrieval_query(
            question,
            conversation_id,
        )

        contextual_question = (
            self._build_contextual_question(
                question,
                conversation_id,
            )
        )

        # Stage 1: Retrieve relevant passages.
        retrieval_start = time.perf_counter()

        try:
            retrieved, retrieval_diagnostics = self._retrieve(
                retrieval_query
            )

        except Exception as exc:
            raise RuntimeError(
                f"Document retrieval failed: {exc}"
            ) from exc

        timings["retrieval_ms"] = round(
            (
                time.perf_counter() - retrieval_start
            ) * 1000,
            2,
        )

        # Stage 2: Format evidence and citations.
        context_start = time.perf_counter()

        context, citations = self._format_context(
            retrieved
        )

        timings["context_ms"] = round(
            (
                time.perf_counter() - context_start
            ) * 1000,
            2,
        )

        has_retrieved_evidence = bool(
            context and retrieved
        )

        evidence_supported = False

        answer = OUT_OF_SCOPE_MESSAGE

        generation_error = None
        generation_mode = "not_run"
        provider_error = None
        usage_metadata = {}
        finish_reason = None

        # Stage 3: Generate an answer using the evidence.
        if has_retrieved_evidence:

            # Grounding instructions are maintained centrally
            # in LLMGenerator.SYSTEM_PROMPT to avoid duplication.
            generation_question = contextual_question

            generation_start = time.perf_counter()

            try:
                generated = self.generator.generate(
                    question=generation_question,
                    context=context,
                    temperature=0.0,
                )

                answer = (
                    str(generated).strip()
                    if generated is not None
                    else ""
                )

                generation_mode = getattr(
                    self.generator,
                    "last_generation_mode",
                    "unknown",
                )

                provider_error = getattr(
                    self.generator,
                    "last_provider_error",
                    None,
                )

                usage_metadata = getattr(
                    self.generator,
                    "last_usage_metadata",
                    {},
                )

                finish_reason = getattr(
                    self.generator,
                    "last_finish_reason",
                    None,
                )

            except Exception as exc:
                generation_error = str(exc)
                generation_mode = "generation_error"
                answer = OUT_OF_SCOPE_MESSAGE

            timings["generation_ms"] = round(
                (
                    time.perf_counter() - generation_start
                ) * 1000,
                2,
            )

            # Retrieved passages do not automatically prove
            # that every generated statement is supported.
            is_abstention = self._is_abstention(
                answer
            )

            evidence_supported = (
                bool(answer)
                and not is_abstention
                and generation_mode in {
                    "gemini",
                    "ollama",
                }
            )

            if is_abstention or not answer:
                answer = (
                    answer
                    if answer
                    else OUT_OF_SCOPE_MESSAGE
                )

        # Citations identify retrieved passages.
        # They are not claim-level verification.
        if not has_retrieved_evidence:
            citations = []

        # Stage 4: Store conversation history.
        self._remember(
            conversation_id,
            question,
            answer,
            evidence_supported=evidence_supported,
        )

        timings["total_ms"] = round(
            (
                time.perf_counter() - total_start
            ) * 1000,
            2,
        )

        return {
            "answer": answer,
            "citations": citations,
            "retrieved_documents": retrieved,
            "retrieval_count": len(retrieved),
            "conversation_id": conversation_id,
            "used_conversation_history": (
                used_conversation_history
            ),
            "retrieval_query": retrieval_query,
            "timings_ms": timings,
            "retrieval_diagnostics": retrieval_diagnostics,
            "evidence_supported": evidence_supported,
            "has_retrieved_evidence": has_retrieved_evidence,
            "generation_error": generation_error,
            "generation_mode": generation_mode,
            "provider_error": provider_error,
            "usage_metadata": usage_metadata,
            "finish_reason": finish_reason,
        }

    # ---------------------------------------------------------
    # Bounded conversation history
    # ---------------------------------------------------------

    def _remember(
        self,
        conversation_id: str,
        question: str,
        answer: str,
        evidence_supported: bool = False,
    ) -> None:

        history = self._get_history(
            conversation_id
        )

        history.append({
            "question": question,
            "answer": answer,
            "evidence_supported": evidence_supported,
        })

        max_turns = max(
            1,
            int(MAX_CONVERSATION_TURNS),
        )

        self._conversations[conversation_id] = (
            history[-max_turns:]
        )

        self.history = [
            {
                "question": turn["question"],
                "answer": turn["answer"],
            }
            for turn in self._get_history("default")
        ]

    def get_history(
        self,
        conversation_id: str = "default",
    ) -> list[dict[str, str]]:

        return [
            {
                "question": turn["question"],
                "answer": turn["answer"],
            }
            for turn in self._get_history(
                conversation_id
            )
        ]

    def clear_history(
        self,
        conversation_id: str = "default",
    ) -> None:

        self._conversations.pop(
            conversation_id,
            None,
        )

        if conversation_id == "default":
            self.history = []
