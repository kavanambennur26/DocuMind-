
import logging
from pathlib import Path
from typing import Any

import pymupdf

from src.ingestion.document_loader import load_document, validate_file
from src.ingestion.chunker import chunk_documents
from src.ingestion.ocr import extract_scanned_pdf
from src.retrieval.vector_store import DocumentVectorStore


class DocumentProcessor:
    """End-to-end document ingestion and indexing."""

    def __init__(
        self,
        vector_store: DocumentVectorStore | None = None,
        chunk_strategy: str = "recursive",
        enable_ocr: bool = True,
    ):
        self.vector_store = vector_store or DocumentVectorStore()
        self.chunk_strategy = chunk_strategy
        self.enable_ocr = enable_ocr

    def _extract_mixed_pdf(
        self,
        path: Path,
    ) -> tuple[list[dict[str, Any]], int]:
        """Extract selectable text and OCR only pages without text."""
        extracted_pages = []
        ocr_page_count = 0

        with pymupdf.open(path) as pdf:
            scanned_page_numbers = {
                page_number
                for page_number, page in enumerate(pdf, start=1)
                if not page.get_text("text").strip()
            }

        text_pages = load_document(path)

        pages_by_number = {
            page["page"]: page
            for page in text_pages
            if page.get("page") is not None
        }

        with pymupdf.open(path) as pdf:
            for page_number in range(1, len(pdf) + 1):
                if page_number in pages_by_number:
                    extracted_pages.append(pages_by_number[page_number])

        if self.enable_ocr and scanned_page_numbers:
            ocr_pages = extract_scanned_pdf(path)

            for page in ocr_pages:
                if page["page"] in scanned_page_numbers:
                    extracted_pages.append(page)
                    ocr_page_count += 1

        extracted_pages.sort(key=lambda item: item["page"])

        return extracted_pages, ocr_page_count

    def process_document(
        self,
        file_path: str | Path,
    ) -> dict[str, Any]:
        """Extract, chunk, and index a single document safely."""
        path = Path(file_path)

        try:
            path = validate_file(path)

            extraction_method = "text_extraction"
            ocr_page_count = 0

            if path.suffix.lower() == ".pdf":
                pages, ocr_page_count = self._extract_mixed_pdf(path)

                if ocr_page_count:
                    extraction_method = (
                        "mixed_text_and_ocr"
                        if any(
                            page.get("extraction_method") != "tesseract_ocr"
                            for page in pages
                        )
                        else "ocr"
                    )
            else:
                pages = load_document(path)

            if not pages:
                return {
                    "success": False,
                    "filename": path.name,
                    "pages_extracted": 0,
                    "chunks_created": 0,
                    "indexed_chunks": 0,
                    "ocr_pages": 0,
                    "message": "No extractable text was found.",
                }

            chunks = chunk_documents(
                pages,
                strategy=self.chunk_strategy,
            )

            indexed_count = self.vector_store.add_documents(chunks)

            return {
                "success": indexed_count > 0,
                "filename": path.name,
                "pages_extracted": len(pages),
                "chunks_created": len(chunks),
                "indexed_chunks": indexed_count,
                "ocr_pages": ocr_page_count,
                "extraction_method": extraction_method,
                "message": (
                    "Document processed successfully."
                    if indexed_count > 0
                    else "No indexable text was found."
                ),
            }

        except (FileNotFoundError, ValueError) as exc:
            return {
                "success": False,
                "filename": path.name,
                "pages_extracted": 0,
                "chunks_created": 0,
                "indexed_chunks": 0,
                "ocr_pages": 0,
                "message": str(exc),
            }

        except Exception:
            logging.getLogger(__name__).exception(
                "Document processing failed for %s",
                path.name,
            )

            return {
                "success": False,
                "filename": path.name,
                "pages_extracted": 0,
                "chunks_created": 0,
                "indexed_chunks": 0,
                "ocr_pages": 0,
                "message": (
                    "Could not process this document. "
                    "Please check that it is valid and readable."
                ),
            }

    def process_multiple(
        self,
        file_paths: list[str | Path],
    ) -> list[dict[str, Any]]:
        """Process multiple documents independently."""
        if not file_paths:
            raise ValueError("No files were provided for processing.")

        results = []

        for file_path in file_paths:
            try:
                results.append(self.process_document(file_path))
            except Exception:
                path = Path(file_path)
                logging.getLogger(__name__).exception(
                    "Batch processing failed for %s",
                    path.name,
                )

                results.append({
                    "success": False,
                    "filename": path.name,
                    "pages_extracted": 0,
                    "chunks_created": 0,
                    "indexed_chunks": 0,
                    "ocr_pages": 0,
                    "message": (
                        "Could not process this document. "
                        "Please check that it is valid and readable."
                    ),
                })

        return results
