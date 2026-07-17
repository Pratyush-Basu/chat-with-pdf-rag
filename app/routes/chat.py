"""
chat.py - Conversational Chat Endpoint

POST /chat

Handles RAG-powered question answering:
1. Validate and parse request
2. Run RAG pipeline (retrieve → prompt → generate)
3. Return grounded answer with source citations

Supports conversational memory via session_id parameter.
"""

from fastapi import APIRouter, HTTPException, status
from app.models.request_models import ChatRequest
from app.models.response_models import ChatResponse
from app.services.rag_pipeline import RAGPipeline
from app.utils.logger import get_logger

logger = get_logger(__name__)

router = APIRouter()

# Module-level RAG pipeline instance (avoids re-initialization per request)
_rag_pipeline: RAGPipeline | None = None


def _get_pipeline() -> RAGPipeline:
    """Lazy singleton RAG pipeline initialization."""
    global _rag_pipeline
    if _rag_pipeline is None:
        _rag_pipeline = RAGPipeline()
    return _rag_pipeline


@router.post(
    "",
    response_model=ChatResponse,
    summary="Chat with PDF",
    description="Ask a question about the uploaded PDF using RAG with conversational memory",
)
async def chat(request: ChatRequest) -> ChatResponse:
    """
    Processes a user's chat query through the RAG pipeline.

    Pipeline:
    Query → Embedding → Milvus Search → Prompt Build → Ollama LLM → Response

    Args:
        request: Validated ChatRequest with query, session_id, and top_k

    Returns:
        ChatResponse with generated answer and source snippets
    """
    logger.info(
        f"Chat request | session='{request.session_id}' | "
        f"query='{request.query[:60]}...' | top_k={request.top_k}"
    )

    pipeline = _get_pipeline()

    try:
        answer, sources = await pipeline.run(
            query=request.query,
            session_id=request.session_id,
            top_k=request.top_k,
        )
    except RuntimeError as e:
        # LLM or Milvus service errors
        logger.error(f"RAG pipeline error: {e}")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=str(e),
        )
    except Exception as e:
        logger.error(f"Unexpected chat error: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="An unexpected error occurred while processing your query.",
        )

    return ChatResponse(
        success=True,
        answer=answer,
        session_id=request.session_id,
        sources=sources,
    )
