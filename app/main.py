"""
main.py - FastAPI Application Entry Point

Initializes the FastAPI app with:
- Lifespan context management (startup/shutdown hooks)
- CORS middleware for frontend communication
- Centralized route registration
- Global exception handling
- Single-file frontend serving (no static mounts needed)
"""

from contextlib import asynccontextmanager
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, FileResponse
import os

from app.routes import upload, chat, health
from app.db.milvus_client import MilvusClient
from app.utils.logger import get_logger


logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Lifespan context manager for startup and shutdown events.
    Initializes Milvus connection and collection on startup.
    """
    logger.info("Starting Chat-with-PDF application...")
    
    # Initialize Milvus collection on startup
    try:
        client = MilvusClient()
        client.initialize_collection()
        logger.info("Milvus collection initialized successfully.")
    except Exception as e:
        logger.error(f"Failed to initialize Milvus: {e}")
        # Allow app to start even if Milvus isn't ready (health check will report it)
    
    yield  # Application runs here
    
    # Cleanup on shutdown
    logger.info("Shutting down Chat-with-PDF application...")
    try:
        from pymilvus import connections
        connections.disconnect("default")
        logger.info("Milvus connection closed.")
    except Exception as e:
        logger.warning(f"Error during Milvus disconnect: {e}")


def create_app() -> FastAPI:
    """
    Application factory - creates and configures the FastAPI instance.
    """
    app = FastAPI(
        title="Chat with PDF",
        description="Production-grade RAG application for semantic PDF querying",
        version="1.0.0",
        docs_url="/api/docs",
        redoc_url="/api/redoc",
        lifespan=lifespan,
    )

    # ---------------------------------------------------------------------------
    # CORS Middleware
    # ---------------------------------------------------------------------------
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],          # Tighten this in production
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # ---------------------------------------------------------------------------
    # Global Exception Handler
    # ---------------------------------------------------------------------------
    @app.exception_handler(Exception)
    async def global_exception_handler(request: Request, exc: Exception):
        logger.error(f"Unhandled exception on {request.url}: {exc}", exc_info=True)
        return JSONResponse(
            status_code=500,
            content={
                "success": False,
                "message": "Internal server error. Please try again.",
                "error": str(exc),
            },
        )

    # ---------------------------------------------------------------------------
    # API Route Registration
    # ---------------------------------------------------------------------------
    app.include_router(health.router, prefix="/health", tags=["Health"])
    app.include_router(upload.router, prefix="/upload", tags=["Upload"])
    app.include_router(chat.router, prefix="/chat", tags=["Chat"])

    # ---------------------------------------------------------------------------
    # Frontend Serving — single self-contained HTML file, no static mounts
    # ---------------------------------------------------------------------------
    frontend_index = os.path.join(
        os.path.dirname(os.path.dirname(__file__)), "frontend", "index.html"
    )

    @app.get("/", include_in_schema=False)
    async def serve_frontend():
        return FileResponse(frontend_index)

    logger.info("FastAPI application configured successfully.")
    return app


app = create_app()
