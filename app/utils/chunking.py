"""
chunking.py - Semantic Text Chunking Utilities

Implements sliding-window chunking with configurable:
- Chunk size (in characters)
- Overlap between consecutive chunks

Preserves context across chunk boundaries.
"""

from typing import List
from app.utils.logger import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Chunking Configuration
# ---------------------------------------------------------------------------
DEFAULT_CHUNK_SIZE = 800     # characters per chunk
DEFAULT_OVERLAP = 120        # overlapping characters between consecutive chunks


def chunk_text(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_OVERLAP,
) -> List[str]:
    """
    Splits input text into overlapping chunks for semantic search indexing.

    The sliding window approach ensures that sentences split at chunk
    boundaries are still captured in adjacent chunks, preserving context
    for accurate retrieval.

    Args:
        text:       Raw document text to split
        chunk_size: Target character length per chunk
        overlap:    Number of overlapping characters between consecutive chunks

    Returns:
        List of text chunk strings
    """
    if not text or not text.strip():
        logger.warning("Received empty or whitespace-only text for chunking.")
        return []

    text = text.strip()
    chunks: List[str] = []
    start = 0
    total_length = len(text)

    while start < total_length:
        end = min(start + chunk_size, total_length)
        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        # Slide forward by (chunk_size - overlap) to create overlap window
        step = chunk_size - overlap
        if step <= 0:
            # Safety: avoid infinite loop if overlap >= chunk_size
            step = chunk_size
        start += step

    logger.debug(f"Chunked text into {len(chunks)} chunks (size={chunk_size}, overlap={overlap}).")
    return chunks


def clean_text(text: str) -> str:
    """
    Cleans extracted PDF text by:
    - Collapsing multiple newlines
    - Removing null bytes
    - Normalizing excessive whitespace

    Args:
        text: Raw extracted text from PDF

    Returns:
        Cleaned text string
    """
    import re

    # Remove null bytes
    text = text.replace("\x00", "")

    # Normalize multiple consecutive newlines → double newline (paragraph break)
    text = re.sub(r"\n{3,}", "\n\n", text)

    # Collapse multiple spaces/tabs into a single space
    text = re.sub(r"[ \t]+", " ", text)

    # Strip leading/trailing whitespace per line
    lines = [line.strip() for line in text.splitlines()]
    text = "\n".join(lines)

    return text.strip()
