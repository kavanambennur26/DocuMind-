
import re
from typing import Any

from langchain_text_splitters import RecursiveCharacterTextSplitter

from config.settings import CHUNK_SIZE, CHUNK_OVERLAP


def _split_text(text: str) -> list[str]:
    """Split text into overlapping chunks."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,
    )
    return splitter.split_text(text)


def _sentence_chunks(text: str) -> list[str]:
    """Group complete sentences into approximately sized chunks."""
    sentences = re.split(r"(?<=[.!?])\s+", text.strip())

    chunks = []
    current = ""

    for sentence in sentences:
        sentence = sentence.strip()

        if not sentence:
            continue

        if len(sentence) > CHUNK_SIZE:
            if current:
                chunks.append(current)
                current = ""

            chunks.extend(_split_text(sentence))
            continue

        candidate = f"{current} {sentence}".strip()

        if len(candidate) <= CHUNK_SIZE:
            current = candidate
        else:
            if current:
                chunks.append(current)

            # Retain a small sentence overlap where practical.
            overlap = current[-CHUNK_OVERLAP:] if current else ""
            current = f"{overlap} {sentence}".strip()

            if len(current) > CHUNK_SIZE:
                chunks.extend(_split_text(current))
                current = ""

    if current:
        chunks.append(current)

    return chunks


def chunk_documents(
    documents: list[dict[str, Any]],
    strategy: str = "recursive",
) -> list[dict[str, Any]]:
    """
    Convert extracted document pages into chunks.

    Each output chunk retains source, page, and file type metadata.
    Strategies: recursive or semantic.
    """
    if strategy not in {"recursive", "semantic"}:
        raise ValueError(
            "strategy must be 'recursive' or 'semantic'."
        )

    output = []

    for document in documents:
        text = document.get("text", "").strip()

        if not text:
            continue

        if strategy == "semantic":
            pieces = _sentence_chunks(text)
        else:
            pieces = _split_text(text)

        for index, piece in enumerate(pieces):
            if not piece.strip():
                continue

            output.append({
                "text": piece,
                "source": document.get("source", "unknown"),
                "page": document.get("page"),
                "file_type": document.get("file_type", "unknown"),
                "chunk_index": index,
                "chunk_id": (
                    f"{document.get('source', 'unknown')}"
                    f"_{document.get('page', 'na')}_{index}"
                ),
            })

    return output
