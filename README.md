# ⚖️ LegalMind — RAG-Based Legal Document Chatbot

A production-ready **Retrieval-Augmented Generation (RAG)** chatbot that answers legal questions strictly from a private document corpus, with verifiable citations and multi-turn conversation support.

---

## 📁 Project Structure

```
legal_rag_chatbot/
├── streamlit_app.py          # ✅ Main UI — run this
├── build_index.py            # One-time document ingestion + FAISS index builder
├── requirements.txt          # Python dependencies
├── .env.example              # Config template — copy to .env
├── .streamlit/
│   └── config.toml           # Disables file watcher (fixes transformers warnings)
├── config/
│   └── config.py             # Centralized env-driven configuration
├── src/
│   ├── ingestion.py          # Document loading (PDF + TXT) + chunking
│   ├── retrieval.py          # Embeddings + FAISS vector store + semantic search
│   └── generation.py         # LLM integration (Groq / Anthropic / OpenAI)
├── documents/                # ← Place your .pdf and .txt files here
│   ├── employment_contract.txt
│   ├── privacy_policy.txt
│   └── terms_and_conditions.txt
└── evaluation/
    ├── evaluate.py           # 20-question benchmark suite
```

---

## 🚀 Quick Start

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Configure API key
```bash
cp .env.example .env
```
Edit `.env` and set your key:
```env
# Pick ONE provider:
LLM_PROVIDER=groq
GROQ_API_KEY=your_groq_api_key_here

# or Anthropic:
# LLM_PROVIDER=anthropic
# ANTHROPIC_API_KEY=your_anthropic_key_here

# or OpenAI:
# LLM_PROVIDER=openai
# OPENAI_API_KEY=your_openai_key_here
```

### 3. Add your documents
Place `.pdf` or `.txt` files in the `documents/` folder.

### 4. Build the vector index
```bash
python build_index.py
```
Run this **once** (or whenever you add new documents).

### 5. Launch the app
```bash
streamlit run streamlit_app.py
```
Opens at **http://localhost:8501**

### 6. Run the evaluation suite
```bash
python evaluation/evaluate.py
```

---

## 🤖 Supported LLM Providers

| Provider   | Default Model               | Set in `.env`               |
|------------|-----------------------------|-----------------------------|
| **Groq**   | `llama-3.3-70b-versatile`   | `GROQ_API_KEY=...`          |
| Anthropic  | `claude-sonnet-4-20250514`  | `ANTHROPIC_API_KEY=...`     |
| OpenAI     | `gpt-4o`                    | `OPENAI_API_KEY=...`        |

Provider is **auto-detected** from whichever key is present in `.env`. Groq takes priority if multiple keys are set. Override with `LLM_PROVIDER=groq|anthropic|openai`.

**Groq model options:**
```
llama-3.3-70b-versatile   (default, best quality)
llama-3.1-8b-instant      (fastest)
mixtral-8x7b-32768        (long context)
```

---

## 🔧 Technical Design

### Chunking Strategy
- **Splitter:** `RecursiveCharacterTextSplitter`
- **Chunk size:** 800 characters (~200 tokens)
- **Overlap:** 100 characters
- **Split order:** `\n\n` → `\n` → `. ` → ` ` → `""`
- **Why:** Paragraph-first splitting keeps legal clauses intact. 800-char chunks are rich enough for context but precise enough for retrieval. Overlap prevents losing content at boundaries.

### Embedding Approach
- **Primary:** `all-MiniLM-L6-v2` via HuggingFace Sentence Transformers (384-dim, normalized)
- **Offline fallback:** Local TF-IDF + TruncatedSVD (LSA) — no internet or API key required
- Embeddings are L2-normalized, enabling cosine similarity via dot product in FAISS

### Retrieval Method
- **Vector DB:** FAISS (`IndexFlatL2` on normalized vectors ≈ cosine similarity)
- **Top-K:** 3 chunks per query (configurable via `TOP_K_RESULTS`)
- **Persistence:** FAISS index + fitted embedding model saved to `./vector_store/`

### Citation System
Every response includes:
- Source document filename
- Chunk number / total chunks in that document
- Approximate relevance score

### Conversation Management
- `ConversationManager` keeps a sliding window of the last 8 turns
- Prior turns injected into each LLM call for context-aware follow-up questions

---

## ⚙️ Configuration Reference

All settings in `.env` (see `.env.example`):

| Variable            | Default               | Description                         |
|---------------------|-----------------------|-------------------------------------|
| `LLM_PROVIDER`      | auto-detected         | `groq`, `anthropic`, or `openai`    |
| `GROQ_API_KEY`      | —                     | Groq API key                        |
| `ANTHROPIC_API_KEY` | —                     | Anthropic API key                   |
| `OPENAI_API_KEY`    | —                     | OpenAI API key                      |
| `LLM_MODEL`         | per-provider default  | Override model name                 |
| `EMBEDDING_MODEL`   | `all-MiniLM-L6-v2`    | HuggingFace embedding model         |
| `CHUNK_SIZE`        | `800`                 | Characters per chunk                |
| `CHUNK_OVERLAP`     | `100`                 | Overlap between chunks              |
| `TOP_K_RESULTS`     | `3`                   | Chunks retrieved per query          |
| `VECTOR_STORE_PATH` | `./vector_store`      | FAISS index save location           |
| `DOCUMENTS_PATH`    | `./documents`         | Input documents folder              |

---

## 🐛 Common Issues & Fixes

### Black screen on launch
Remove any custom CSS overriding `.stApp` background. The current version uses Streamlit's native light theme with scoped styles only.

### `ModuleNotFoundError: No module named 'torchvision'` spam
Harmless Streamlit file-watcher bug scanning `transformers` internals. Fixed by `.streamlit/config.toml`:
```toml
[server]
fileWatcherType = "none"
```

### `AttributeError: 'Groq' object has no attribute 'messages'`
Groq uses the OpenAI-compatible API (`client.chat.completions.create`), not Anthropic's `client.messages.create`. Fixed in `src/generation.py` — `_call_llm()` routes per provider automatically.

### Vector store not found
Run `python build_index.py` before launching the app.

### HuggingFace model download fails
System automatically falls back to local TF-IDF + SVD embeddings — no action needed.

---

## 📊 Evaluation

20-question benchmark across 3 documents and 8 categories:

| Category       | Questions |
|----------------|-----------|
| Benefits       | 1         |
| Termination    | 2         |
| Non-compete    | 2         |
| IP Rights      | 2         |
| Data Retention | 2         |
| Security       | 3         |
| Pricing / SLA  | 4         |
| User Rights    | 2         |
| Offboarding    | 2         |

Results saved to `evaluation/evaluation_report.json`.

---

## 🧰 Stack

| Component   | Technology                                       |
|-------------|--------------------------------------------------|
| UI          | Streamlit                                        |
| LLM         | Groq / Anthropic Claude / OpenAI GPT-4o          |
| Framework   | LangChain                                        |
| Vector DB   | FAISS (faiss-cpu)                                |
| Embeddings  | Sentence Transformers / TF-IDF + SVD (fallback)  |
| PDF Parsing | pypdf                                            |
| Config      | python-dotenv                                    |