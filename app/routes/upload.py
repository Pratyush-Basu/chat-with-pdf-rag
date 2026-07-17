"""
upload.py - PDF Upload and Indexing Endpoint

POST /upload

Handles the full PDF ingestion pipeline:
1. Validate uploaded file (PDF MIME type, size limit)
2. Extract text using PyMuPDF
3. Chunk text with sliding window
4. Generate embeddings in batch
5. Insert into Milvus vector store
6. Return upload summary

Accepts multipart/form-data with a single PDF file.
"""

import re
from fastapi import APIRouter, UploadFile, File, HTTPException, status
from app.models.response_models import UploadResponse
from app.services.pdf_service import extract_text_from_pdf
from app.services.embedding_service import EmbeddingService
from app.db.milvus_client import MilvusClient
from app.utils.chunking import chunk_text
from app.utils.logger import get_logger

logger = get_logger(__name__)

router = APIRouter()

# Upload configuration
MAX_FILE_SIZE_MB = 50
MAX_FILE_SIZE_BYTES = MAX_FILE_SIZE_MB * 1024 * 1024


def _sanitize_doc_id(filename: str) -> str:
    """
    Converts a filename into a safe Milvus-compatible document ID.
    Replaces non-alphanumeric characters with underscores.
    """
    base = filename.rsplit(".", 1)[0]  # Remove extension
    safe = re.sub(r"[^a-zA-Z0-9_]", "_", base)
    return safe[:100]  # Limit length


@router.post(
    "",
    response_model=UploadResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload and Index PDF",
    description="Upload a PDF file, extract text, generate embeddings, and store in Milvus",
)
async def upload_pdf(
    file: UploadFile = File(..., description="PDF file to upload and index"),
) -> UploadResponse:
    """
    Ingests a PDF document into the RAG system.

    Pipeline:
    PDF Upload → Text Extraction → Chunking → Embedding → Milvus Insertion

    Args:
        file: Uploaded PDF file (multipart/form-data)

    Returns:
        UploadResponse with indexing statistics
    """
    # ---- 1. Validate file type ----
    if not file.filename or not file.filename.lower().endswith(".pdf"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Only PDF files are accepted. Please upload a .pdf file.",
        )

    logger.info(f"Processing upload: '{file.filename}'")

    # ---- 2. Read file bytes ----
    pdf_bytes = await file.read()

    if not pdf_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty.",
        )

    if len(pdf_bytes) > MAX_FILE_SIZE_BYTES:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=f"File exceeds maximum allowed size of {MAX_FILE_SIZE_MB}MB.",
        )

    # ---- 3. Extract PDF text ----
    try:
        text, page_count = extract_text_from_pdf(pdf_bytes, file.filename)
    except ValueError as e:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=str(e),
        )
    except RuntimeError as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(e),
        )

    logger.info(f"Extracted {len(text)} characters from {page_count} page(s).")

    # ---- 4. Chunk text ----
    chunks = chunk_text(text)

    if not chunks:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="No text content could be chunked from the PDF.",
        )

    logger.info(f"Created {len(chunks)} text chunks.")

    # ---- 5. Generate embeddings ----
    try:
        embedder = EmbeddingService()
        embeddings = embedder.embed_texts(chunks)
    except Exception as e:
        logger.error(f"Embedding generation failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to generate embeddings: {e}",
        )

    logger.info(f"Generated {len(embeddings)} embeddings.")

    # ---- 6. Insert into Milvus ----
    doc_id = _sanitize_doc_id(file.filename)

    try:
        milvus = MilvusClient()
        # Remove any existing chunks for this doc (idempotent re-upload)
        milvus.delete_by_doc_id(doc_id)
        inserted_count = milvus.insert_chunks(
            doc_id=doc_id,
            chunks=chunks,
            embeddings=embeddings,
        )
    except Exception as e:
        logger.error(f"Milvus insertion failed: {e}")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to store embeddings in vector database: {e}",
        )

    logger.info(
        f"Successfully indexed '{file.filename}' → doc_id='{doc_id}', "
        f"chunks={inserted_count}, pages={page_count}"
    )

    return UploadResponse(
        success=True,
        message=f"PDF processed and indexed successfully. {inserted_count} chunks stored.",
        filename=file.filename,
        chunks=inserted_count,
        doc_id=doc_id,
    )
