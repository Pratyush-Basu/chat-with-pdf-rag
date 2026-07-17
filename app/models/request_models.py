"""
request_models.py - Pydantic Request Schemas

Defines validated input models for all API endpoints.
Provides automatic request validation with clear error messages.
"""

from pydantic import BaseModel, Field, validator
from typing import Optional


class ChatRequest(BaseModel):
    """
    Request body schema for POST /chat endpoint.
    
    Attributes:
        query:      User's question or message
        session_id: Unique session identifier for conversational memory
        top_k:      Number of document chunks to retrieve (default: 5)
    """
    query: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="User's question about the uploaded PDF",
        example="What is the main conclusion of this document?",
    )
    session_id: str = Field(
        ...,
        min_length=1,
        max_length=128,
        description="Unique session ID for conversational memory tracking",
        example="session_abc123",
    )
    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Number of document chunks to retrieve for context",
    )

    @validator("query")
    def query_must_not_be_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("Query must not be empty or whitespace.")
        return v.strip()

    @validator("session_id")
    def session_id_strip(cls, v: str) -> str:
        return v.strip()

    class Config:
        json_schema_extra = {
            "example": {
                "query": "What are the key findings?",
                "session_id": "user_session_001",
                "top_k": 5,
            }
        }
