"""
health.py - Health Check Endpoint

GET /health

Provides a comprehensive system health status including:
- Milvus connectivity
- Ollama reachability and model availability
- Embedding model load status
- Application version

Used by monitoring systems, load balancers, and debugging.
"""

from fastapi import APIRouter
from app.models.response_models import HealthResponse
from app.db.milvus_client import MilvusClient
from app.services.llm_service import LLMService
from app.services.embedding_service import EmbeddingService
from app.utils.logger import get_logger

logger = get_logger(__name__)

router = APIRouter()


@router.get(
    "",
    response_model=HealthResponse,
    summary="System Health Check",
    description="Returns health status of all system components",
)
async def health_check() -> HealthResponse:
    """
    Performs live health checks on all critical services.
    
    Returns overall status as 'healthy' only if all services are up.
    Returns 'degraded' if any service is unreachable.
    """
    services = {}
    all_healthy = True

    # ---- Milvus Health Check ----
    try:
        client = MilvusClient()
        stats = client.collection_stats()
        services["milvus"] = {
            "status": "connected",
            "entities": stats.get("num_entities", 0),
            "collection": stats.get("name", "unknown"),
        }
        logger.debug("Milvus health check: OK")
    except Exception as e:
        services["milvus"] = {"status": "error", "error": str(e)}
        all_healthy = False
        logger.warning(f"Milvus health check failed: {e}")

    # ---- Ollama Health Check ----
    try:
        llm = LLMService()
        ollama_status = await llm.health_check()
        services["ollama"] = {
            "status": "reachable" if ollama_status["reachable"] else "unreachable",
            "model_available": ollama_status["model_available"],
            "available_models": ollama_status.get("available_models", []),
        }
        if not ollama_status["reachable"]:
            all_healthy = False
        logger.debug(f"Ollama health check: reachable={ollama_status['reachable']}")
    except Exception as e:
        services["ollama"] = {"status": "error", "error": str(e)}
        all_healthy = False
        logger.warning(f"Ollama health check failed: {e}")

    # ---- Embedding Model Health Check ----
    try:
        embedder = EmbeddingService()
        dim = embedder.embedding_dimension
        services["embedding_model"] = {
            "status": "loaded",
            "model": "all-MiniLM-L6-v2",
            "dimension": dim,
        }
        logger.debug(f"Embedding model health check: loaded, dim={dim}")
    except Exception as e:
        services["embedding_model"] = {"status": "error", "error": str(e)}
        all_healthy = False
        logger.warning(f"Embedding model health check failed: {e}")

    overall_status = "healthy" if all_healthy else "degraded"
    logger.info(f"Health check complete: {overall_status}")

    return HealthResponse(
        status=overall_status,
        services=services,
        version="1.0.0",
    )
