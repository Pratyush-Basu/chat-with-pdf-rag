"""
llm_service.py - Ollama Local LLM Inference Service

Provides a clean abstraction for local LLM inference via Ollama.
Uses the llama3.2:1b model for low-latency, lightweight responses.

Design:
- Async HTTP requests to Ollama REST API
- Streaming-capable (currently non-streaming for simplicity)
- Configurable model via environment variable
- Connection health checking
- Clean error handling with fallback messages
"""

import os
import json
from typing import Optional

import httpx

from app.utils.logger import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Ollama Configuration
# ---------------------------------------------------------------------------
OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:1b")
OLLAMA_TIMEOUT = float(os.getenv("OLLAMA_TIMEOUT", "120"))  # seconds


class LLMService:
    """
    Service for local LLM inference via Ollama API.

    Abstracts Ollama's REST API behind a clean generate() interface.
    Supports future model switching via environment variable.
    """

    def __init__(self):
        self._base_url = OLLAMA_HOST.rstrip("/")
        self._model = OLLAMA_MODEL
        self._timeout = OLLAMA_TIMEOUT
        logger.info(f"LLMService initialized: model='{self._model}', host='{self._base_url}'")

    async def generate(
        self,
        prompt: str,
        temperature: float = 0.1,
        max_tokens: Optional[int] = 1024,
    ) -> str:
        """
        Sends a prompt to Ollama and returns the generated response text.

        Uses low temperature (0.1) for factual, grounded responses.
        Higher temperature introduces creativity but risks hallucination.

        Args:
            prompt:      Full formatted prompt string
            temperature: Sampling temperature (lower = more deterministic)
            max_tokens:  Maximum tokens in generated response

        Returns:
            Generated response text string

        Raises:
            RuntimeError: If Ollama API call fails
        """
        payload = {
            "model": self._model,
            "prompt": prompt,
            "stream": False,  # Non-streaming for simpler response handling
            "options": {
                "temperature": temperature,
                "num_predict": max_tokens,
                "top_p": 0.9,
                "repeat_penalty": 1.1,
            },
        }

        logger.debug(f"Sending prompt to Ollama ({len(prompt)} chars)...")

        try:
            async with httpx.AsyncClient(timeout=self._timeout) as client:
                response = await client.post(
                    f"{self._base_url}/api/generate",
                    json=payload,
                )
                response.raise_for_status()

            data = response.json()
            answer = data.get("response", "").strip()

            if not answer:
                logger.warning("Ollama returned empty response.")
                return "Not available in document"

            logger.info(f"Ollama generated response ({len(answer)} chars).")
            return answer

        except httpx.ConnectError:
            logger.error("Cannot connect to Ollama. Is the Ollama server running?")
            raise RuntimeError(
                "Ollama service is not reachable. "
                "Please ensure Ollama is running with: ollama serve"
            )
        except httpx.TimeoutException:
            logger.error(f"Ollama request timed out after {self._timeout}s.")
            raise RuntimeError("LLM inference timed out. Try a shorter query.")
        except httpx.HTTPStatusError as e:
            logger.error(f"Ollama API error {e.response.status_code}: {e.response.text}")
            raise RuntimeError(f"Ollama API error: {e.response.status_code}")
        except Exception as e:
            logger.error(f"Unexpected LLM error: {e}")
            raise RuntimeError(f"LLM inference failed: {e}")

    async def health_check(self) -> dict:
        """
        Checks if Ollama service is reachable and the model is available.

        Returns:
            Dict with keys: reachable (bool), model_available (bool), error (str|None)
        """
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                # Check if Ollama is running
                response = await client.get(f"{self._base_url}/api/tags")
                response.raise_for_status()

                data = response.json()
                models = [m.get("name", "") for m in data.get("models", [])]
                model_available = any(self._model in m for m in models)

                return {
                    "reachable": True,
                    "model_available": model_available,
                    "available_models": models,
                    "error": None,
                }
        except Exception as e:
            return {
                "reachable": False,
                "model_available": False,
                "available_models": [],
                "error": str(e),
            }
