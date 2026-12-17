"""
Step 1 of the pipeline: TEXT EXTRACTION.

Reads educational content from a TXT or PDF file (or any file-like object that
Streamlit's uploader returns) and returns clean Unicode text.
"""

from __future__ import annotations

import io
from pathlib import Path
from typing import Tuple

from utils.config import MAX_CHARS, MAX_FILE_MB
from utils.exceptions import (
    EmptyInputError,
    FileTooLargeError,
    PDFExtractionError,
    UnsupportedFileError,
)

SUPPORTED_EXTENSIONS = (".txt", ".pdf")
_TEXT_ENCODINGS = ("utf-8", "utf-8-sig", "utf-16", "cp1252", "latin-1")


def extract_text_from_txt(data: bytes) -> str:
    """Decode a TXT file, trying several common encodings."""
    for encoding in _TEXT_ENCODINGS:
        try:
            return data.decode(encoding)
        except (UnicodeDecodeError, UnicodeError):
            continue
    return data.decode("utf-8", errors="ignore")


def extract_text_from_pdf(data: bytes) -> str:
    """Extract selectable text from a PDF using pypdf."""
    try:
        from pypdf import PdfReader
        from pypdf.errors import PdfReadError
    except ImportError as exc:  # pragma: no cover - depends on installation
        raise PDFExtractionError(
            "The 'pypdf' package is not installed.",
            "Run:  pip install pypdf",
        ) from exc

    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            try:
                # Many "protected" PDFs open with an empty password.
                if not reader.decrypt(""):
                    raise PDFExtractionError("The PDF is password-protected.")
            except PDFExtractionError:
                raise
            except Exception as exc:
                raise PDFExtractionError("The PDF is encrypted and cannot be opened.") from exc

        pages = []
        for page in reader.pages:
            try:
                pages.append(page.extract_text() or "")
            except Exception:
                pages.append("")  # one bad page should not break the whole file
    except PDFExtractionError:
        raise
    except (PdfReadError, ValueError, OSError, KeyError, TypeError) as exc:
        raise PDFExtractionError("This file is not a valid PDF or is damaged.") from exc
    except Exception as exc:  # pypdf can raise many different errors on broken files
        raise PDFExtractionError("This file is not a valid PDF or is damaged.") from exc

    text = "\n\n".join(p for p in pages if p.strip())
    if not text.strip():
        raise PDFExtractionError(
            "No selectable text was found in this PDF (it may be a scanned image)."
        )
    return text


def extract_text(filename: str, data: bytes) -> Tuple[str, list]:
    """
    Extract text from an uploaded file.

    Returns (text, warnings). Raises a QGError subclass with a friendly message
    when the file cannot be used.
    """
    warnings = []
    ext = Path(filename or "").suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise UnsupportedFileError(
            f"'{ext or 'this file'}' files are not supported.",
            "Please upload a .txt or .pdf file.",
        )
    if not data:
        raise EmptyInputError("The uploaded file is empty.")
    if len(data) > MAX_FILE_MB * 1024 * 1024:
        raise FileTooLargeError(
            f"The file is larger than {MAX_FILE_MB} MB.",
            "Upload a smaller file or split it into chapters.",
        )

    text = extract_text_from_pdf(data) if ext == ".pdf" else extract_text_from_txt(data)

    if not text.strip():
        raise EmptyInputError("The file does not contain any readable text.")
    if len(text) > MAX_CHARS:
        text = text[:MAX_CHARS]
        warnings.append(
            f"The file is very long, so only the first {MAX_CHARS:,} characters were used."
        )
    return text, warnings
