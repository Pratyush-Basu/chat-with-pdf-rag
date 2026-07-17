"""
pdf_service.py - PDF Text Extraction Service

Handles PDF ingestion using PyMuPDF (fitz):
- Binary PDF extraction from uploaded file bytes
- Page-level text extraction
- Text cleaning and normalization

Provides a clean interface for the upload pipeline.
"""

import fitz  # PyMuPDF
from typing import Tuple

from app.utils.chunking import clean_text
from app.utils.logger import get_logger

logger = get_logger(__name__)


def extract_text_from_pdf(pdf_bytes: bytes, filename: str = "document") -> Tuple[str, int]:
    """
    Extracts and cleans text content from a PDF file's binary data.

    Uses PyMuPDF (fitz) for fast, reliable text extraction.
    Handles multi-page PDFs by concatenating page content with
    paragraph separators for better chunking downstream.

    Args:
        pdf_bytes: Raw binary content of the uploaded PDF
        filename:  Original filename for logging context

    Returns:
        Tuple of (cleaned_text: str, page_count: int)

    Raises:
        ValueError: If the PDF is empty or unreadable
        RuntimeError: If PyMuPDF fails to open the document
    """
    logger.info(f"Extracting text from PDF: '{filename}' ({len(pdf_bytes)} bytes)")

    try:
        doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    except Exception as e:
        logger.error(f"Failed to open PDF '{filename}': {e}")
        raise RuntimeError(f"Cannot open PDF file: {e}")

    page_count = doc.page_count

    if page_count == 0:
        raise ValueError("PDF document contains no pages.")

    logger.info(f"PDF '{filename}' has {page_count} page(s). Starting extraction...")

    pages_text = []
    for page_num in range(page_count):
        page = doc.load_page(page_num)
        
        # Extract text with layout preservation
        raw_text = page.get_text("text")
        
        if raw_text.strip():
            pages_text.append(raw_text)
        else:
            logger.debug(f"  Page {page_num + 1}: no extractable text (possibly image-based).")

    doc.close()

    if not pages_text:
        raise ValueError(
            "No extractable text found in PDF. "
            "The document may be image-based and require OCR."
        )

    # Join pages with clear separator then clean
    raw_combined = "\n\n".join(pages_text)
    cleaned = clean_text(raw_combined)

    logger.info(
        f"Extraction complete: {page_count} pages → {len(cleaned)} characters."
    )
    return cleaned, page_count
