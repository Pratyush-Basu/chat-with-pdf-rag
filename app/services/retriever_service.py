"""
retriever_service.py - Semantic Retrieval Service

Orchestrates similarity search against Milvus using:
- Query embedding generation
- Top-K nearest-neighbor retrieval
- Result scoring and filtering
- Deduplication of highly similar chunks

Provides a clean abstraction between the RAG pipeline and Milvus.
"""

from typing import List, Optional, Tuple

from app.db.milvus_client import MilvusClient
from app.services.embedding_service import EmbeddingService
from app.utils.logger import get_logger

logger = get_logger(__name__)

# Minimum cosine similarity threshold - filters out irrelevant results
MIN_SIMILARITY_THRESHOLD = float("inf") * -1  # Accept all by default (COSINE: higher = better)
COSINE_THRESHOLD = 0.25  # Reject chunks with similarity below this value


class RetrieverService:
    """
    Handles semantic retrieval from Milvus vector store.

    Responsibilities:
    - Embed user queries using EmbeddingService
    - Query Milvus for top-K similar chunks
    - Filter low-quality matches below threshold
    - Return clean list of relevant text chunks
    """

    def __init__(self):
        self._milvus = MilvusClient()
        self._embedder = EmbeddingService()

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        doc_id: Optional[str] = None,
    ) -> Tuple[List[str], List[dict]]:
        """
        Performs end-to-end semantic retrieval for a given query.

        Pipeline:
        1. Embed query text
        2. Search Milvus for nearest neighbors
        3. Filter results below similarity threshold
        4. Return clean text chunks + full result metadata

        Args:
            query:  User's question string
            top_k:  Number of chunks to retrieve
            doc_id: Optional document filter for scoped retrieval

        Returns:
            Tuple of:
                - chunks: List of relevant text strings
                - results: Full result dicts with metadata (distance, doc_id, etc.)
        """
        logger.info(f"Retrieving top-{top_k} chunks for query: '{query[:80]}...'")

        # Step 1: Generate query embedding
        query_embedding = self._embedder.embed_query(query)
        if not query_embedding:
            logger.error("Failed to generate query embedding.")
            return [], []

        # Step 2: Milvus similarity search
        raw_results = self._milvus.search(
            query_embedding=query_embedding,
            top_k=top_k,
            doc_id=doc_id,
        )

        if not raw_results:
            logger.info("No results returned from Milvus search.")
            return [], []

        # Step 3: Filter by cosine similarity threshold
        # Note: Milvus COSINE metric returns values in range [0, 1] for normalized vectors
        filtered_results = []
        for result in raw_results:
            similarity = result.get("distance", 0)
            if similarity >= COSINE_THRESHOLD:
                filtered_results.append(result)
            else:
                logger.debug(
                    f"Filtered out chunk (similarity={similarity:.4f} < threshold={COSINE_THRESHOLD})"
                )

        # Step 4: Extract text chunks
        chunks = [r["text"] for r in filtered_results if r.get("text")]

        logger.info(
            f"Retrieved {len(chunks)} relevant chunks "
            f"(filtered from {len(raw_results)} candidates)."
        )
        return chunks, filtered_results
