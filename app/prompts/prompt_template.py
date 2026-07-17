"""
prompt_template.py - Grounded RAG Prompt Templates

Implements strict grounded prompting to prevent hallucinations.
The LLM is instructed to answer ONLY from retrieved context.
"""

from typing import List


# ---------------------------------------------------------------------------
# System Prompt - Core Instruction Set
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = """You are a precise and helpful document assistant.

Your task is to answer the user's question based ONLY on the provided document context.

Rules you MUST follow:
1. Answer ONLY using information present in the provided context.
2. Do NOT use prior knowledge or external information.
3. If the answer is NOT found in the context, respond with exactly: "Not available in document"
4. Be concise, accurate, and factual.
5. Do not fabricate, guess or infer beyond what the context explicitly states.
6. If the user asks a follow-up question, use the conversation history to maintain coherence.
"""


def build_rag_prompt(
    query: str,
    context_chunks: List[str],
    conversation_history: List[dict],
) -> str:
    """
    Constructs a grounded RAG prompt combining:
    - Retrieved document context
    - Conversational history (sliding window)
    - User's current query

    Args:
        query:                User's current question
        context_chunks:       Retrieved document chunks from Milvus
        conversation_history: List of prior {role, content} message dicts

    Returns:
        Fully formatted prompt string ready for Ollama inference
    """
    # ---- Build context block ----
    if context_chunks:
        context_block = "\n\n---\n\n".join(
            f"[Chunk {i+1}]:\n{chunk}" for i, chunk in enumerate(context_chunks)
        )
    else:
        context_block = "No relevant context found in the document."

    # ---- Build conversation history block ----
    history_block = ""
    if conversation_history:
        history_lines = []
        for msg in conversation_history:
            role = msg.get("role", "user").capitalize()
            content = msg.get("content", "")
            history_lines.append(f"{role}: {content}")
        history_block = "\n".join(history_lines)

    # ---- Assemble full prompt ----
    prompt_parts = [
        SYSTEM_PROMPT,
        "\n=== DOCUMENT CONTEXT ===\n",
        context_block,
    ]

    if history_block:
        prompt_parts.append("\n=== CONVERSATION HISTORY ===\n")
        prompt_parts.append(history_block)

    prompt_parts.append("\n=== CURRENT QUESTION ===\n")
    prompt_parts.append(f"User: {query}")
    prompt_parts.append("\nAssistant:")

    return "\n".join(prompt_parts)


def build_standalone_query_prompt(query: str, history: List[dict]) -> str:
    """
    Reformulates a follow-up question into a standalone query.
    Used to improve embedding search quality for contextual questions.

    Args:
        query:   User's current (possibly contextual) question
        history: Recent conversation history

    Returns:
        Reformulated standalone query string prompt
    """
    if not history:
        return query

    history_text = "\n".join(
        f"{m['role'].capitalize()}: {m['content']}" for m in history[-3:]
    )

    return (
        f"Given this conversation:\n{history_text}\n\n"
        f"Rewrite the following question as a standalone question that includes all necessary context:\n"
        f"Question: {query}\n"
        f"Standalone question:"
    )
