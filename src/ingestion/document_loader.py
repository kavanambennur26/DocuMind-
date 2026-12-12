
from pathlib import Path
from typing import Any

import pymupdf
from docx import Document

from config.settings import MAX_FILE_SIZE_MB, UPLOAD_DIR


SUPPORTED_EXTENSIONS = {".pdf", ".docx"}


def validate_file(file_path: str | Path) -> Path:
    """Validate document existence, format, and size."""
    path = Path(file_path)

    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Document not found: {path}")

    if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported format: {path.suffix}. "
            "Only PDF and DOCX are supported."
        )

    size_mb = path.stat().st_size / (1024 * 1024)

    if size_mb > MAX_FILE_SIZE_MB:
        raise ValueError(
            f"{path.name} is {size_mb:.1f} MB; "
            f"maximum allowed is {MAX_FILE_SIZE_MB} MB."
        )

    return path


def extract_pdf(path: Path) -> list[dict[str, Any]]:
    """Extract text from each PDF page, preserving page numbers."""
    pages = []

    with pymupdf.open(path) as pdf:
        for page_number, page in enumerate(pdf, start=1):
            text = page.get_text("text").strip()

            if text:
                pages.append({
                    "text": text,
                    "source": path.name,
                    "page": page_number,
                    "file_type": "pdf",
                })

    return pages


def extract_docx(path: Path) -> list[dict[str, Any]]:
    """Extract paragraphs and tables from a DOCX document."""
    document = Document(path)

    content = []

    for paragraph in document.paragraphs:
        text = paragraph.text.strip()
        if text:
            content.append(text)

    for table in document.tables:
        for row in table.rows:
            cells = [
                cell.text.strip().replace("\n", " ")
                for cell in row.cells
            ]
            content.append(" | ".join(cells))

    combined_text = "\n".join(content).strip()

    if not combined_text:
        return []

    # DOCX does not provide reliable page boundaries.
    # Use page=None rather than inventing page numbers.
    return [{
        "text": combined_text,
        "source": path.name,
        "page": None,
        "file_type": "docx",
    }]


def load_document(file_path: str | Path) -> list[dict[str, Any]]:
    """Load one supported document."""
    path = validate_file(file_path)

    if path.suffix.lower() == ".pdf":
        return extract_pdf(path)

    return extract_docx(path)


def load_multiple_documents(
    file_paths: list[str | Path],
) -> list[dict[str, Any]]:
    """Load multiple documents and combine their extracted pages."""
    if not file_paths:
        raise ValueError("No documents were provided.")

    all_pages = []

    for file_path in file_paths:
        all_pages.extend(load_document(file_path))

    return all_pages


def save_uploaded_file(uploaded_file) -> Path:
    """Save a Streamlit UploadedFile safely in the upload directory."""
    filename = Path(uploaded_file.name).name
    suffix = Path(filename).suffix.lower()

    if suffix not in SUPPORTED_EXTENSIONS:
        raise ValueError("Only PDF and DOCX files are supported.")

    if uploaded_file.size > MAX_FILE_SIZE_MB * 1024 * 1024:
        raise ValueError(
            f"File exceeds the {MAX_FILE_SIZE_MB} MB upload limit."
        )

    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

    destination = UPLOAD_DIR / filename
    destination.write_bytes(uploaded_file.getbuffer())

    return destination
