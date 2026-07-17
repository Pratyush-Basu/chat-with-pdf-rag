"""
embedding_service.py - Semantic Embedding Generation Service

Provides efficient, cached sentence embedding generation using
the sentence-transformers library with the all-MiniLM-L6-v2 model.

Design decisions:
- Model loaded once at module initialization (singleton pattern)
- Batch encoding to minimize overhead
- Thread-safe for FastAPI async context (model is CPU-bound, uses executor)
"""

import os
from typing import List
from functools import lru_cache

from sentence_transformers import SentenceTransformer

from app.utils.logger import get_logger

logger = get_logger(__name__)

# Model identifier - change here to swap embedding model globally
EMBEDDING_MODEL_NAME = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")


@lru_cache(maxsize=1)
def _load_model() -> SentenceTransformer:
    """
    Loads the SentenceTransformer model exactly once (cached singleton).
    Subsequent calls return the cached model instance.

    Returns:
        Loaded SentenceTransformer model
    """
    logger.info(f"Loading embedding model: '{EMBEDDING_MODEL_NAME}'...")
    model = SentenceTransformer(EMBEDDING_MODEL_NAME)
    logger.info(
        f"Embedding model '{EMBEDDING_MODEL_NAME}' loaded. "
        f"Output dimension: {model.get_sentence_embedding_dimension()}"
    )
    return model


class EmbeddingService:
    """
    Service for generating semantic embeddings from text.
    
    Wraps SentenceTransformer with a clean, reusable interface
    supporting both single-text and batch encoding.
    """

    def __init__(self):
        # Model loaded lazily on first use (or reused from cache)
        self._model: SentenceTransformer = _load_model()

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """
        Generates embeddings for a batch of text strings.

        Uses batch encoding for efficiency (avoids per-call overhead).
        Normalize embeddings to unit vectors for cosine similarity search.

        Args:
            texts: List of text strings to embed

        Returns:
            List of embedding vectors (each a list of floats)
        """
        if not texts:
            return []

        logger.debug(f"Generating embeddings for {len(texts)} text(s).")

        # normalize_embeddings=True → produces unit vectors aligned with cosine metric
        embeddings = self._model.encode(
            texts,
            batch_size=32,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

        # Convert numpy arrays to Python lists for JSON serialization / Milvus insert
        result = [emb.tolist() for emb in embeddings]
        logger.debug(f"Embedding generation complete. Shape: ({len(result)}, {len(result[0]) if result else 0})")
        return result

    def embed_query(self, query: str) -> List[float]:
        """
        Generates a single embedding for a search query.

        Args:
            query: User's search query string

        Returns:
            Single embedding vector as a list of floats
        """
        embeddings = self.embed_texts([query])
        return embeddings[0] if embeddings else []

    @property
    def embedding_dimension(self) -> int:
        """Returns the output dimension of the loaded embedding model."""
        return self._model.get_sentence_embedding_dimension()
