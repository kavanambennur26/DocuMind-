
import os
import re

import requests

from config.settings import (
    LLM_PROVIDER,
    OLLAMA_BASE_URL,
    OLLAMA_MODEL,
    GEMINI_API_KEY,
)


OUT_OF_SCOPE_MESSAGE = (
    "I could not find sufficient information in the uploaded documents "
    "to answer this question reliably."
)


SYSTEM_PROMPT = """
You are DocuMind, a general-purpose document intelligence assistant.

GROUNDING:
- Answer exclusively from the supplied document evidence.
- Never invent facts, numbers, dates, names or citations.
- Do not use outside knowledge to fill missing information.
- If evidence is insufficient, clearly state this.
- Never confuse information from different documents.

ANSWER QUALITY:
- Answer the actual question directly.
- Handle technical, analytical, comparative and multi-part questions.
- Preserve important figures, units and qualifications.
- Be concise, accurate and complete.
- Use bullets when they improve clarity.
- Do not repeat information unnecessarily.

CONVERSATION:
- Use conversation history only to resolve references.
- Verify factual claims against current document evidence.

CITATIONS:
- Cite only document names and page numbers in the evidence.
- Place citations near the claims they support.
- Never invent page numbers.

Return only the answer.
"""


class LLMGenerator:
    """Grounded Gemini/Ollama generation with offline fallback."""

    def __init__(self):

        self.provider = LLM_PROVIDER.lower().strip()

        self.gemini_model = os.getenv(
            "GEMINI_MODEL",
            "gemini-3.5-flash-lite",
        ).strip()

        self.timeout = float(
            os.getenv("LLM_TIMEOUT_SECONDS", "45")
        )

        # Shorter default output to reduce generation work.
        self.max_output_tokens = int(
            os.getenv("LLM_MAX_OUTPUT_TOKENS", "512")
        )

        self.thinking_level = os.getenv(
            "GEMINI_THINKING_LEVEL",
            "MINIMAL",
        ).upper().strip()

        if self.timeout <= 0:
            raise ValueError("LLM timeout must be positive.")

        if not 1 <= self.max_output_tokens <= 65536:
            raise ValueError("Invalid maximum output token limit.")

        if self.thinking_level not in {
            "MINIMAL", "LOW", "MEDIUM", "HIGH"
        }:
            raise ValueError("Invalid Gemini thinking level.")

        self.session = requests.Session()

        self.last_provider_error = None
        self.last_generation_mode = "not_started"
        self.last_usage_metadata = {}
        self.last_finish_reason = None

    # -----------------------------------------------------
    # Main generation interface
    # -----------------------------------------------------

    def generate(
        self,
        question: str,
        context: str,
        temperature: float = 0.0,
    ) -> str:

        if not isinstance(question, str) or not question.strip():
            raise ValueError("Question cannot be empty.")

        if not isinstance(context, str) or not context.strip():
            self.last_generation_mode = "no_evidence"
            return OUT_OF_SCOPE_MESSAGE

        if (
            isinstance(temperature, bool)
            or not isinstance(temperature, (int, float))
            or not 0 <= temperature <= 2
        ):
            raise ValueError("Temperature must be between 0 and 2.")

        self.last_provider_error = None
        self.last_generation_mode = "not_started"
        self.last_usage_metadata = {}
        self.last_finish_reason = None

        try:
            if self.provider == "gemini":
                answer = self._generate_gemini(
                    question.strip(),
                    context.strip(),
                )

            elif self.provider == "ollama":
                answer = self._generate_ollama(
                    question.strip(),
                    context.strip(),
                    float(temperature),
                )

            else:
                raise RuntimeError(
                    f"Unsupported LLM provider: {self.provider}"
                )

            self.last_generation_mode = self.provider
            return answer

        except Exception as exc:

            self.last_provider_error = (
                f"{type(exc).__name__}: {exc}"
            )

            self.last_generation_mode = "extractive_fallback"

            fallback = self._extractive_fallback(
                question,
                context,
            )

            if fallback:
                return (
                    fallback
                    + "\n\n"
                    "[Offline extractive fallback: "
                    "the configured language model was unavailable.]"
                )

            return OUT_OF_SCOPE_MESSAGE

    # -----------------------------------------------------
    # Gemini generation
    # -----------------------------------------------------

    def _generate_gemini(
        self,
        question: str,
        context: str,
    ) -> str:

        if not GEMINI_API_KEY:
            raise RuntimeError("Gemini API key is missing.")

        if not self.gemini_model:
            raise RuntimeError("Gemini model is not configured.")

        url = (
            "https://generativelanguage.googleapis.com/"
            "v1beta/models/"
            f"{self.gemini_model}:generateContent"
        )

        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": GEMINI_API_KEY,
        }

        user_prompt = (
            f"DOCUMENT EVIDENCE:\n{context}\n\n"
            f"QUESTION:\n{question}\n\n"
            "Answer accurately using only the evidence. "
            "Keep the response concise while covering all parts "
            "of the question."
        )

        payload = {
            "systemInstruction": {
                "parts": [
                    {"text": SYSTEM_PROMPT}
                ]
            },
            "contents": [
                {
                    "role": "user",
                    "parts": [
                        {"text": user_prompt}
                    ],
                }
            ],
            "generationConfig": {
                "candidateCount": 1,
                "maxOutputTokens": self.max_output_tokens,
                "thinkingConfig": {
                    "thinkingLevel": self.thinking_level,
                },
            },
        }

        last_error = None

        for attempt in range(2):

            try:
                response = self.session.post(
                    url,
                    headers=headers,
                    json=payload,
                    timeout=self.timeout,
                )

                if response.status_code in {
                    400, 401, 403, 404, 429
                }:
                    raise RuntimeError(
                        f"Gemini API HTTP {response.status_code}: "
                        f"{response.text[:1000]}"
                    )

                if response.status_code >= 500:
                    raise requests.HTTPError(
                        f"Gemini server error: "
                        f"HTTP {response.status_code}"
                    )

                response.raise_for_status()

                try:
                    data = response.json()
                except ValueError as exc:
                    raise RuntimeError(
                        "Gemini returned invalid JSON."
                    ) from exc

                return self._parse_gemini_response(data)

            except (
                requests.Timeout,
                requests.ConnectionError,
                requests.HTTPError,
            ) as exc:

                last_error = exc

                if attempt == 0:
                    continue

                raise RuntimeError(
                    f"Gemini request failed after retry: {exc}"
                ) from exc

        raise RuntimeError(
            f"Gemini request failed: {last_error}"
        )

    def _parse_gemini_response(
        self,
        data: dict,
    ) -> str:

        if not isinstance(data, dict):
            raise RuntimeError("Unexpected Gemini response.")

        self.last_usage_metadata = (
            data.get("usageMetadata", {})
        )

        feedback = data.get("promptFeedback", {})
        block_reason = feedback.get("blockReason")

        if block_reason:
            raise RuntimeError(
                f"Gemini blocked the request: {block_reason}"
            )

        candidates = data.get("candidates", [])

        if not candidates:
            raise RuntimeError("Gemini returned no candidates.")

        candidate = candidates[0]

        self.last_finish_reason = candidate.get(
            "finishReason",
            "UNKNOWN",
        )

        if self.last_finish_reason in {
            "SAFETY",
            "RECITATION",
            "BLOCKLIST",
            "PROHIBITED_CONTENT",
            "SPII",
        }:
            raise RuntimeError(
                "Gemini could not complete the response: "
                f"{self.last_finish_reason}"
            )

        parts = candidate.get(
            "content",
            {},
        ).get("parts", [])

        answer = "\n".join(
            part["text"]
            for part in parts
            if (
                isinstance(part, dict)
                and isinstance(part.get("text"), str)
                and part["text"].strip()
                and not part.get("thought", False)
            )
        ).strip()

        if not answer:
            raise RuntimeError("Gemini returned an empty answer.")

        return answer

    # -----------------------------------------------------
    # Ollama generation
    # -----------------------------------------------------

    def _generate_ollama(
        self,
        question: str,
        context: str,
        temperature: float,
    ) -> str:

        url = (
            f"{OLLAMA_BASE_URL.rstrip('/')}/api/generate"
        )

        prompt = (
            f"{SYSTEM_PROMPT}\n\n"
            f"DOCUMENT EVIDENCE:\n{context}\n\n"
            f"QUESTION:\n{question}"
        )

        response = self.session.post(
            url,
            json={
                "model": OLLAMA_MODEL,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": temperature,
                    "num_predict": self.max_output_tokens,
                },
            },
            timeout=self.timeout,
        )

        response.raise_for_status()

        data = response.json()

        answer = str(
            data.get("response", "")
        ).strip()

        if not answer:
            raise RuntimeError("Ollama returned an empty answer.")

        self.last_usage_metadata = {
            "prompt_eval_count": data.get("prompt_eval_count"),
            "eval_count": data.get("eval_count"),
            "total_duration": data.get("total_duration"),
        }

        return answer

    # -----------------------------------------------------
    # Offline extractive fallback
    # -----------------------------------------------------

    @staticmethod
    def _extract_passages(
        context: str,
    ) -> str:

        pattern = re.compile(
            r"(?ms)"
            r"^\[Evidence\s+\d+[^\]]*\]\s*\n"
            r".*?^Passage:\s*\n"
            r"(.*?)"
            r"(?=^\[Evidence\s+\d+[^\]]*\]|\Z)"
        )

        matches = pattern.findall(context)

        if matches:
            return "\n".join(matches)

        cleaned = re.sub(
            r"(?m)^\[Evidence\s+\d+[^\]]*\]\s*",
            "",
            context,
        )

        cleaned = re.sub(
            r"(?m)^(Document:|Source:|Page:?).*$",
            "",
            cleaned,
        )

        cleaned = re.sub(
            r"(?m)^Passage:\s*$",
            "",
            cleaned,
        )

        return cleaned

    @staticmethod
    def _extractive_fallback(
        question: str,
        context: str,
    ) -> str:

        stop_words = {
            "the", "and", "for", "from", "with", "that",
            "this", "are", "was", "were", "what", "which",
            "their", "they", "them", "into", "using", "based",
            "answer", "document", "documents", "evidence",
            "about", "have", "has", "had", "will", "would",
            "could", "should", "can", "you", "your", "does",
            "did", "how", "why", "when", "where", "please",
            "explain", "describe", "tell", "give", "show",
        }

        def tokenize(text: str) -> set[str]:

            return {
                word.lower()
                for word in re.findall(
                    r"[a-zA-Z0-9]+",
                    text,
                )
                if (
                    len(word) > 2
                    and word.lower() not in stop_words
                )
            }

        question_terms = tokenize(question)

        if not question_terms:
            return ""

        clean_context = (
            LLMGenerator._extract_passages(context)
        )

        sentences = re.split(
            r"(?<=[.!?])\s+|\n+",
            clean_context,
        )

        candidates = []
        seen = set()

        for index, sentence in enumerate(sentences):

            sentence = sentence.strip()

            if len(sentence) < 20 or sentence in seen:
                continue

            seen.add(sentence)

            sentence_terms = tokenize(sentence)

            if not sentence_terms:
                continue

            overlap = question_terms.intersection(
                sentence_terms
            )

            if not overlap:
                continue

            coverage = (
                len(overlap) / len(question_terms)
            )

            precision = (
                len(overlap) / len(sentence_terms)
            )

            score = (
                0.75 * coverage
                + 0.25 * precision
            )

            candidates.append({
                "index": index,
                "text": sentence,
                "score": score,
            })

        if not candidates:
            return ""

        candidates.sort(
            key=lambda item: item["score"],
            reverse=True,
        )

        selected = candidates[:5]

        selected.sort(
            key=lambda item: item["index"]
        )

        return "\n".join(
            f"- {item['text']}"
            for item in selected
        )
