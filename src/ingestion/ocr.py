
import os
from pathlib import Path
from typing import Any

import pymupdf
import pytesseract
from PIL import Image

from config.settings import MAX_FILE_SIZE_MB


DEFAULT_TESSERACT_PATHS = [
    Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe"),
    Path(r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe"),
]


def configure_tesseract(executable_path: str | None = None) -> None:
    """Configure the Tesseract executable."""
    if executable_path:
        executable = Path(executable_path)
    else:
        existing = Path(pytesseract.pytesseract.tesseract_cmd)

        if existing.is_file():
            return

        executable = next(
            (
                candidate
                for candidate in DEFAULT_TESSERACT_PATHS
                if candidate.is_file()
            ),
            None,
        )

        if executable is None:
            raise FileNotFoundError(
                "Tesseract OCR was not found. Install Tesseract or "
                "provide its executable path."
            )

    if not executable.is_file():
        raise FileNotFoundError(
            f"Tesseract executable not found: {executable}"
        )

    pytesseract.pytesseract.tesseract_cmd = str(executable)


def extract_scanned_pdf(
    file_path: str | Path,
    language: str = "eng",
    dpi: int = 200,
    executable_path: str | None = None,
) -> list[dict[str, Any]]:
    """Extract text from scanned PDF pages using Tesseract OCR."""
    path = Path(file_path)

    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"PDF not found: {path}")

    if path.suffix.lower() != ".pdf":
        raise ValueError("OCR currently supports PDF files only.")

    if path.stat().st_size > MAX_FILE_SIZE_MB * 1024 * 1024:
        raise ValueError("PDF exceeds the configured file-size limit.")

    if not 72 <= dpi <= 600:
        raise ValueError("DPI must be between 72 and 600.")

    if not language or not language.strip():
        raise ValueError("OCR language cannot be empty.")

    configure_tesseract(executable_path)

    available_languages = pytesseract.get_languages(config="")

    if language not in available_languages:
        raise ValueError(
            f"OCR language '{language}' is not installed. "
            f"Available languages: {', '.join(available_languages)}"
        )

    results = []

    with pymupdf.open(path) as pdf:
        for page_number, page in enumerate(pdf, start=1):
            pixmap = page.get_pixmap(
                dpi=dpi,
                colorspace=pymupdf.csRGB,
                alpha=False,
            )

            image = Image.frombytes(
                "RGB",
                (pixmap.width, pixmap.height),
                pixmap.samples,
            )

            extracted_text = pytesseract.image_to_string(
                image,
                lang=language,
            ).strip()

            if extracted_text:
                results.append({
                    "text": extracted_text,
                    "source": path.name,
                    "page": page_number,
                    "file_type": "pdf_ocr",
                    "extraction_method": "tesseract_ocr",
                })

    return results
