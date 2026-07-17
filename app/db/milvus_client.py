"""
milvus_client.py - Milvus Vector Database Connection Manager

Manages the full lifecycle of Milvus operations:
- Connection management
- Collection creation with IVF_FLAT index
- Vector insertion
- Similarity search
- Collection health checks

Uses cosine similarity for semantic search alignment with
sentence-transformers' output space.
"""

import os
from typing import List, Optional
from pymilvus import (
    connections,
    Collection,
    CollectionSchema,
    FieldSchema,
    DataType,
    utility,
)

from app.utils.logger import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Milvus Configuration (from environment variables)
# ---------------------------------------------------------------------------
MILVUS_HOST = os.getenv("MILVUS_HOST", "localhost")
MILVUS_PORT = int(os.getenv("MILVUS_PORT", "19530"))
COLLECTION_NAME = os.getenv("MILVUS_COLLECTION", "pdf_chunks")
EMBEDDING_DIM = int(os.getenv("EMBEDDING_DIM", "384"))   # all-MiniLM-L6-v2 output dim


class MilvusClient:
    """
    Singleton-style Milvus client managing connections and collection operations.
    
    Collection Schema:
        - id:        Auto-generated primary key
        - doc_id:    Source document identifier (for multi-doc filtering)
        - chunk_id:  Unique chunk index within the document
        - text:      Raw chunk text (for context retrieval)
        - embedding: Float vector of dimension EMBEDDING_DIM
    """

    _collection: Optional[Collection] = None

    def __init__(self):
        self._connect()

    def _connect(self) -> None:
        """Establishes connection to Milvus standalone instance."""
        try:
            connections.connect(
                alias="default",
                host=MILVUS_HOST,
                port=MILVUS_PORT,
            )
            logger.info(f"Connected to Milvus at {MILVUS_HOST}:{MILVUS_PORT}")
        except Exception as e:
            logger.error(f"Failed to connect to Milvus: {e}")
            raise

    def initialize_collection(self) -> Collection:
        """
        Creates the Milvus collection if it doesn't exist, then loads it.
        Uses IVF_FLAT index with cosine metric for fast approximate search.

        Returns:
            Loaded Milvus Collection object
        """
        if utility.has_collection(COLLECTION_NAME):
            logger.info(f"Collection '{COLLECTION_NAME}' already exists. Loading...")
            self._collection = Collection(COLLECTION_NAME)
            self._collection.load()
            return self._collection

        logger.info(f"Creating new collection '{COLLECTION_NAME}'...")

        # ---- Schema Definition ----
        fields = [
            FieldSchema(
                name="id",
                dtype=DataType.INT64,
                is_primary=True,
                auto_id=True,
                description="Auto-generated primary key",
            ),
            FieldSchema(
                name="doc_id",
                dtype=DataType.VARCHAR,
                max_length=256,
                description="Source document identifier",
            ),
            FieldSchema(
                name="chunk_id",
                dtype=DataType.INT64,
                description="Chunk index within document",
            ),
            FieldSchema(
                name="text",
                dtype=DataType.VARCHAR,
                max_length=4096,
                description="Raw chunk text content",
            ),
            FieldSchema(
                name="embedding",
                dtype=DataType.FLOAT_VECTOR,
                dim=EMBEDDING_DIM,
                description="Semantic embedding vector",
            ),
        ]

        schema = CollectionSchema(
            fields=fields,
            description="PDF document chunk embeddings for semantic search",
        )

        self._collection = Collection(name=COLLECTION_NAME, schema=schema)
        logger.info(f"Collection '{COLLECTION_NAME}' created.")

        # ---- IVF_FLAT Index for cosine similarity ----
        index_params = {
            "index_type": "IVF_FLAT",
            "metric_type": "COSINE",
            "params": {"nlist": 128},   # Number of cluster centroids
        }
        self._collection.create_index(
            field_name="embedding",
            index_params=index_params,
        )
        logger.info("IVF_FLAT index created on embedding field.")

        self._collection.load()
        logger.info(f"Collection '{COLLECTION_NAME}' loaded into memory.")

        return self._collection

    def get_collection(self) -> Collection:
        """
        Returns the loaded collection, initializing if necessary.
        """
        if self._collection is None:
            return self.initialize_collection()
        return self._collection

    def insert_chunks(
        self,
        doc_id: str,
        chunks: List[str],
        embeddings: List[List[float]],
    ) -> int:
        """
        Inserts document chunks and their embeddings into Milvus.

        Args:
            doc_id:     Source document identifier
            chunks:     List of raw text chunk strings
            embeddings: Corresponding embedding vectors

        Returns:
            Number of successfully inserted entities
        """
        if len(chunks) != len(embeddings):
            raise ValueError(
                f"Chunk count ({len(chunks)}) != embedding count ({len(embeddings)})"
            )

        collection = self.get_collection()

        # Build insertion data - chunk_ids as sequential integers
        data = [
            [doc_id] * len(chunks),                    # doc_id column
            list(range(len(chunks))),                   # chunk_id column
            [text[:4000] for text in chunks],           # text (capped at 4000 chars)
            embeddings,                                 # embedding vectors
        ]

        result = collection.insert(data)
        collection.flush()  # Persist to disk immediately

        inserted_count = len(result.primary_keys)
        logger.info(f"Inserted {inserted_count} chunks for doc_id='{doc_id}'.")
        return inserted_count

    def search(
        self,
        query_embedding: List[float],
        top_k: int = 5,
        doc_id: Optional[str] = None,
    ) -> List[dict]:
        """
        Performs approximate nearest-neighbor search for a query embedding.

        Args:
            query_embedding: Embedding vector for the user's query
            top_k:           Number of top results to return
            doc_id:          Optional filter to restrict search to a specific document

        Returns:
            List of result dicts with keys: text, doc_id, chunk_id, distance
        """
        collection = self.get_collection()

        search_params = {
            "metric_type": "COSINE",
            "params": {"nprobe": 16},   # Higher nprobe = more accurate but slower
        }

        # Optional expression filter for document-scoped retrieval
        expr = f'doc_id == "{doc_id}"' if doc_id else None

        results = collection.search(
            data=[query_embedding],
            anns_field="embedding",
            param=search_params,
            limit=top_k,
            expr=expr,
            output_fields=["text", "doc_id", "chunk_id"],
        )

        hits = []
        for hit in results[0]:
            hits.append({
                "text": hit.entity.get("text"),
                "doc_id": hit.entity.get("doc_id"),
                "chunk_id": hit.entity.get("chunk_id"),
                "distance": hit.distance,
            })

        logger.debug(f"Search returned {len(hits)} results (top_k={top_k}).")
        return hits

    def delete_by_doc_id(self, doc_id: str) -> None:
        """
        Deletes all chunks associated with a given document ID.
        Used when re-uploading or replacing a document.

        Args:
            doc_id: Document identifier to delete
        """
        collection = self.get_collection()
        expr = f'doc_id == "{doc_id}"'
        collection.delete(expr)
        collection.flush()
        logger.info(f"Deleted all chunks for doc_id='{doc_id}'.")

    def collection_stats(self) -> dict:
        """
        Returns basic collection statistics for health monitoring.
        """
        try:
            collection = self.get_collection()
            return {
                "name": COLLECTION_NAME,
                "num_entities": collection.num_entities,
                "status": "loaded",
            }
        except Exception as e:
            return {"name": COLLECTION_NAME, "status": "error", "error": str(e)}
