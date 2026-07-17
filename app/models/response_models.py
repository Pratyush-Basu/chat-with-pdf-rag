"""
response_models.py - Pydantic Response Schemas

Defines clean, typed response schemas for all API endpoints.
Ensures consistent response structure across the entire API.
"""

from pydantic import BaseModel, Field
from typing import List, Optional, Any


class UploadResponse(BaseModel):
    """
    Response schema for POST /upload endpoint.
    
    Attributes:
        success:     Whether the upload and processing succeeded
        message:     Human-readable status message
        filename:    Original uploaded filename
        chunks:      Number of text chunks indexed into Milvus
        doc_id:      Unique document identifier used as Milvus partition reference
    """
    success: bool
    message: str
    filename: str
    chunks: int = Field(default=0, description="Number of indexed text chunks")
    doc_id: str = Field(default="", description="Document identifier")

    class Config:
        json_schema_extra = {
            "example": {
                "success": True,
                "message": "PDF processed and indexed successfully.",
                "filename": "research_paper.pdf",
                "chunks": 42,
                "doc_id": "research_paper_pdf",
            }
        }


class ChatResponse(BaseModel):
    """
    Response schema for POST /chat endpoint.
    
    Attributes:
        success:    Whether the chat response was generated successfully
        answer:     LLM-generated answer grounded in retrieved document chunks
        session_id: Echo of the session ID for client-side tracking
        sources:    Snippets of retrieved context chunks used for grounding
    """
    success: bool
    answer: str
    session_id: str
    sources: List[str] = Field(
        default_factory=list,
        description="Retrieved document snippets used for context",
    )

    class Config:
        json_schema_extra = {
            "example": {
                "success": True,
                "answer": "The document concludes that...",
                "session_id": "user_session_001",
                "sources": ["Chunk text snippet 1...", "Chunk text snippet 2..."],
            }
        }


class HealthResponse(BaseModel):
    """
    Response schema for GET /health endpoint.
    
    Attributes:
        status:   Overall system status ("healthy" or "degraded")
        services: Per-service health status map
        version:  Application version string
    """
    status: str
    services: dict = Field(default_factory=dict)
    version: str = Field(default="1.0.0")

    class Config:
        json_schema_extra = {
            "example": {
                "status": "healthy",
                "services": {
                    "milvus": "connected",
                    "ollama": "reachable",
                    "embedding_model": "loaded",
                },
                "version": "1.0.0",
            }
        }


class ErrorResponse(BaseModel):
    """
    Standard error response schema used by global exception handler.
    """
    success: bool = False
    message: str
    error: Optional[str] = None
