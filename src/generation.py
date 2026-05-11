"""
src/generation.py - LLM integration (Groq / Anthropic / OpenAI), context injection,
                    conversation management
"""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from typing import List, Dict, Tuple
from langchain_core.documents import Document

from config.config import (
    LLM_PROVIDER, LLM_MODEL, SYSTEM_PROMPT, TOP_K_RESULTS,
    GROQ_API_KEY, ANTHROPIC_API_KEY, OPENAI_API_KEY,
)
from src.retrieval import retrieve_chunks, format_context_for_llm, format_citations


# ── LLM client factory ────────────────────────────────────────────────────────

def get_llm_client():
    """Return the appropriate LLM client based on LLM_PROVIDER."""
    if LLM_PROVIDER == "groq":
        from groq import Groq
        return Groq(api_key=GROQ_API_KEY)

    elif LLM_PROVIDER == "anthropic":
        import anthropic
        return anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)

    elif LLM_PROVIDER == "openai":
        from openai import OpenAI
        return OpenAI(api_key=OPENAI_API_KEY)

    else:
        raise ValueError(f"Unknown LLM_PROVIDER: '{LLM_PROVIDER}'. "
                         "Set LLM_PROVIDER=groq, anthropic, or openai in .env")


def _call_llm(client, messages: list) -> str:
    """
    Unified LLM call that handles the different API shapes:
    - Groq  : client.chat.completions.create(...)  → OpenAI-compatible
    - OpenAI: client.chat.completions.create(...)  → same shape as Groq
    - Anthropic: client.messages.create(...)       → different shape
    """
    if LLM_PROVIDER in ("groq", "openai"):
        # Both use the OpenAI-compatible chat completions API
        # System prompt is injected as the first message with role="system"
        full_messages = [{"role": "system", "content": SYSTEM_PROMPT}] + messages
        response = client.chat.completions.create(
            model=LLM_MODEL,
            messages=full_messages,
            max_tokens=1024,
            temperature=0.2,
        )
        return response.choices[0].message.content.strip()

    elif LLM_PROVIDER == "anthropic":
        # Anthropic takes system separately, not inside messages
        response = client.messages.create(
            model=LLM_MODEL,
            max_tokens=1024,
            system=SYSTEM_PROMPT,
            messages=messages,
        )
        return response.content[0].text.strip()


# ── Prompt construction ───────────────────────────────────────────────────────

def build_user_message(query: str, context: str) -> str:
    return f"""RETRIEVED CONTEXT:
{context}

---
USER QUESTION: {query}

Answer based strictly on the context above. Include citations at the end."""


# ── Main generation function ──────────────────────────────────────────────────

def generate_response(
    query: str,
    vectorstore,
    chat_history: List[Dict[str, str]] = None,
    top_k: int = TOP_K_RESULTS,
) -> Tuple[str, str, list]:
    """
    Full RAG pipeline:
    1. Retrieve top-k relevant chunks via FAISS
    2. Format context with chunk labels
    3. Call LLM (Groq / Anthropic / OpenAI) with system prompt + history + context
    4. Return (answer, citations, retrieved_docs)
    """
    if chat_history is None:
        chat_history = []

    # Step 1: Semantic retrieval
    results = retrieve_chunks(query, vectorstore, top_k=top_k)
    if not results:
        return "I could not find relevant information in the provided documents.", "", []

    # Step 2: Format context + citations
    context   = format_context_for_llm(results)
    citations = format_citations(results)

    # Step 3: Build message list (multi-turn history + current query)
    messages = []
    for turn in chat_history:
        messages.append({"role": "user",      "content": turn["user"]})
        messages.append({"role": "assistant", "content": turn["assistant"]})
    messages.append({"role": "user", "content": build_user_message(query, context)})

    # Step 4: Call LLM
    client = get_llm_client()
    answer = _call_llm(client, messages)

    return answer, citations, results


# ── Conversation manager ──────────────────────────────────────────────────────

class ConversationManager:
    """Sliding-window multi-turn chat history (max_turns × 2 messages)."""

    def __init__(self, max_turns: int = 6):
        self.history: List[Dict[str, str]] = []
        self.max_turns = max_turns

    def add_turn(self, user_query: str, assistant_response: str):
        self.history.append({"user": user_query, "assistant": assistant_response})
        if len(self.history) > self.max_turns:
            self.history = self.history[-self.max_turns:]

    def get_history(self) -> List[Dict[str, str]]:
        return self.history.copy()

    def clear(self):
        self.history = []

    def __len__(self):
        return len(self.history)