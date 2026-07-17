"""
memory_service.py - Lightweight Conversational Memory Service

Implements sliding-window session-based memory for follow-up questions.

Design decisions:
- In-memory Python dict (no Milvus, no Redis dependency)
- Sliding window of last N interactions (configurable)
- Keyed by session_id (string)
- Stores (role, content) pairs compatible with prompt templates
- Thread-safe via module-level dict (FastAPI is single-process for dev)

For production scaling, replace with Redis-backed storage.
"""

from typing import List, Dict
from collections import deque

from app.utils.logger import get_logger

logger = get_logger(__name__)

# ---------------------------------------------------------------------------
# Memory Configuration
# ---------------------------------------------------------------------------
MAX_HISTORY_TURNS = 5       # Maximum number of Q&A pairs to retain per session
MAX_CONTENT_LENGTH = 500    # Truncate very long messages to save token budget

# Global session store: {session_id: deque of {role, content} dicts}
_session_store: Dict[str, deque] = {}


class MemoryService:
    """
    Session-based sliding window conversational memory.

    Each session maintains a bounded history of recent exchanges.
    Old messages are evicted automatically when the window is full.

    Memory is intentionally lightweight:
    - No database dependency
    - Minimal token footprint
    - O(1) retrieval per session
    """

    def get_history(self, session_id: str) -> List[dict]:
        """
        Retrieves the conversation history for a session.

        Args:
            session_id: Unique session identifier

        Returns:
            List of message dicts with keys: role, content
            Ordered oldest → newest
        """
        if session_id not in _session_store:
            return []

        history = list(_session_store[session_id])
        logger.debug(f"Retrieved {len(history)} history entries for session '{session_id}'.")
        return history

    def add_interaction(
        self,
        session_id: str,
        user_message: str,
        assistant_message: str,
    ) -> None:
        """
        Adds a Q&A interaction to the session history.

        Automatically evicts the oldest interaction if the window is full.
        Messages are truncated to MAX_CONTENT_LENGTH to keep token usage low.

        Args:
            session_id:         Unique session identifier
            user_message:       User's question
            assistant_message:  Assistant's generated response
        """
        if session_id not in _session_store:
            # Create bounded deque for this session
            # maxlen = MAX_HISTORY_TURNS * 2 (each turn = 1 user + 1 assistant msg)
            _session_store[session_id] = deque(maxlen=MAX_HISTORY_TURNS * 2)

        session = _session_store[session_id]

        # Truncate to limit token usage in prompt context
        truncated_user = user_message[:MAX_CONTENT_LENGTH]
        truncated_assistant = assistant_message[:MAX_CONTENT_LENGTH]

        session.append({"role": "user", "content": truncated_user})
        session.append({"role": "assistant", "content": truncated_assistant})

        logger.debug(
            f"Added interaction to session '{session_id}'. "
            f"History length: {len(session)} messages."
        )

    def clear_session(self, session_id: str) -> None:
        """
        Clears all history for a given session.

        Args:
            session_id: Session to clear
        """
        if session_id in _session_store:
            del _session_store[session_id]
            logger.info(f"Cleared memory for session '{session_id}'.")

    def session_count(self) -> int:
        """Returns the number of active sessions in memory."""
        return len(_session_store)

    def get_recent_context(self, session_id: str, turns: int = 3) -> List[dict]:
        """
        Returns only the most recent N turns of history.
        Used to limit prompt size while preserving recency.

        Args:
            session_id: Unique session identifier
            turns:      Number of recent interactions to return

        Returns:
            List of most recent message dicts
        """
        history = self.get_history(session_id)
        # Each turn = 2 messages (user + assistant)
        return history[-(turns * 2):]
