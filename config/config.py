"""
config.py - Central configuration management for the RAG Legal Chatbot
Supports: Groq, Anthropic, or OpenAI — set LLM_PROVIDER in .env
"""
import os
from dotenv import load_dotenv

load_dotenv()

# ── API Keys ──────────────────────────────────────────────────────────────────
ANTHROPIC_API_KEY: str = os.getenv("ANTHROPIC_API_KEY", "")
GROQ_API_KEY: str      = os.getenv("GROQ_API_KEY", "")
OPENAI_API_KEY: str    = os.getenv("OPENAI_API_KEY", "")

# ── Provider & Model ──────────────────────────────────────────────────────────
# Auto-detect provider from which API key is set, or set LLM_PROVIDER explicitly
# Options: "groq", "anthropic", "openai"
def _detect_provider() -> str:
    explicit = os.getenv("LLM_PROVIDER", "").lower()
    if explicit in ("groq", "anthropic", "openai"):
        return explicit
    if GROQ_API_KEY:
        return "groq"
    if ANTHROPIC_API_KEY:
        return "anthropic"
    if OPENAI_API_KEY:
        return "openai"
    return "groq"  # default

LLM_PROVIDER: str = _detect_provider()

# Default models per provider
_DEFAULT_MODELS = {
    "groq":      "llama-3.3-70b-versatile",
    "anthropic": "claude-sonnet-4-20250514",
    "openai":    "gpt-4o",
}
LLM_MODEL: str = os.getenv("LLM_MODEL", _DEFAULT_MODELS.get(LLM_PROVIDER, "llama-3.3-70b-versatile"))

# ── Embedding Model ───────────────────────────────────────────────────────────
EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")

# ── Chunking ──────────────────────────────────────────────────────────────────
CHUNK_SIZE: int    = int(os.getenv("CHUNK_SIZE", 800))
CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", 100))

# ── Retrieval ─────────────────────────────────────────────────────────────────
TOP_K_RESULTS: int = int(os.getenv("TOP_K_RESULTS", 3))

# ── Paths ─────────────────────────────────────────────────────────────────────
VECTOR_STORE_PATH: str = os.getenv("VECTOR_STORE_PATH", "./vector_store")
DOCUMENTS_PATH: str    = os.getenv("DOCUMENTS_PATH", "./documents")

# ── System Prompt ─────────────────────────────────────────────────────────────
SYSTEM_PROMPT = """You are a precise legal AI assistant for an internal document library.

RULES:
1. Answer ONLY from the provided context chunks. Do not use outside knowledge.
2. If the context does not contain enough information, say: "I could not find relevant information in the provided documents."
3. Always cite sources in this format at the end of your answer:
   📄 Source: [Document Name], Chunk #[N]
4. Be concise, accurate, and professional.
5. For multi-turn conversations, maintain continuity but stay grounded in retrieved context.

Context chunks will be provided with labels like [CHUNK 1 | doc.pdf | chunk #5].
"""