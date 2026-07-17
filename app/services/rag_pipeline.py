"""
rag_pipeline.py - End-to-End RAG Orchestration

Orchestrates the complete Retrieval-Augmented Generation pipeline:

Chat Flow:
  User Query
  → Retrieve conversation history
  → Generate query embedding
  → Semantic search in Milvus
  → Build grounded prompt
  → Generate response via Ollama
  → Save to memory
  → Return answer + sources

Kept custom (no LangChain/LlamaIndex agents) for:
- Full architectural control
- Lower latency
- Transparent debugging
- Modular service composition
"""

from typing import List, Tuple, Optional

from app.services.retriever_service import RetrieverService
from app.services.llm_service import LLMService
from app.services.memory_service import MemoryService
from app.prompts.prompt_template import build_rag_prompt
from app.utils.logger import get_logger

logger = get_logger(__name__)


class RAGPipeline:
    """
    Orchestrates the complete RAG workflow for a single chat request.

    Composes RetrieverService + LLMService + MemoryService into
    a coherent, low-latency pipeline with clean error handling.
    """

    def __init__(self):
        self._retriever = RetrieverService()
        self._llm = LLMService()
        self._memory = MemoryService()

    async def run(
        self,
        query: str,
        session_id: str,
        top_k: int = 5,
        doc_id: Optional[str] = None,
    ) -> Tuple[str, List[str]]:
        """
        Executes the full RAG pipeline for a user query.

        Steps:
        1. Fetch conversation history from memory
        2. Retrieve relevant document chunks from Milvus
        3. Build grounded prompt with context + history
        4. Generate response via Ollama LLM
        5. Persist interaction to session memory
        6. Return answer and source snippets

        Args:
            query:      User's current question
            session_id: Unique session ID for memory tracking
            top_k:      Number of document chunks to retrieve
            doc_id:     Optional document filter for scoped retrieval

        Returns:
            Tuple of (answer: str, source_chunks: List[str])
        """
        logger.info(
            f"RAG pipeline started | session='{session_id}' | query='{query[:60]}...'"
        )

        # Step 1: Get conversation history (sliding window)
        history = self._memory.get_recent_context(session_id, turns=3)
        logger.debug(f"Retrieved {len(history)} history messages for session '{session_id}'.")

        # Step 2: Semantic retrieval from Milvus
        context_chunks, raw_results = self._retriever.retrieve(
            query=query,
            top_k=top_k,
            doc_id=doc_id,
        )

        if not context_chunks:
            logger.warning("No relevant chunks retrieved. Returning fallback response.")
            answer = "Not available in document"
            self._memory.add_interaction(session_id, query, answer)
            return answer, []

        # Step 3: Build grounded RAG prompt
        prompt = build_rag_prompt(
            query=query,
            context_chunks=context_chunks,
            conversation_history=history,
        )

        logger.debug(f"Built prompt ({len(prompt)} chars) with {len(context_chunks)} context chunks.")

        # Step 4: Generate LLM response
        try:
            answer = await self._llm.generate(
                prompt=prompt,
                temperature=0.1,   # Low temp for factual, grounded responses
                max_tokens=512,
            )
        except RuntimeError as e:
            logger.error(f"LLM generation failed: {e}")
            raise

        # Step 5: Persist to session memory
        self._memory.add_interaction(session_id, query, answer)

        # Step 6: Return answer + source snippets (first 200 chars of each)
        source_snippets = [chunk[:200] + "..." for chunk in context_chunks]

        logger.info(
            f"RAG pipeline complete | session='{session_id}' | "
            f"answer_length={len(answer)} | sources={len(context_chunks)}"
        )
        return answer, source_snippets
