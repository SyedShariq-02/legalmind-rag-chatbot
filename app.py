"""
streamlit_app.py - Streamlit UI for the Legal RAG Chatbot
Usage: streamlit run streamlit_app.py
"""
import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

import streamlit as st

from src.retrieval import load_vector_store, retrieve_chunks, format_context_for_llm, format_citations
from src.generation import generate_response, ConversationManager
from src.ingestion import ingest_documents
from config.config import VECTOR_STORE_PATH, DOCUMENTS_PATH, TOP_K_RESULTS

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="LegalMind — RAG Chatbot",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display&family=DM+Mono:wght@400;500&family=DM+Sans:wght@300;400;500;600&display=swap');

/* Global */
html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

/* Hide Streamlit branding */
#MainMenu, footer, header { visibility: hidden; }

/* Main background */
.stApp {
    background: #0f1117;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background: #161b27 !important;
    border-right: 1px solid #2a3148;
}
[data-testid="stSidebar"] * {
    color: #e8e2d4 !important;
}

/* Top header banner */
.header-banner {
    background: linear-gradient(135deg, #1c2235 0%, #0f1117 100%);
    border: 1px solid #2a3148;
    border-radius: 12px;
    padding: 22px 28px 18px;
    margin-bottom: 20px;
    display: flex;
    align-items: center;
    justify-content: space-between;
}
.header-title {
    font-family: 'DM Serif Display', serif;
    font-size: 1.9rem;
    color: #c8a96e;
    margin: 0;
}
.header-sub {
    font-size: 0.82rem;
    color: #7a8099;
    margin-top: 4px;
}
.status-badge {
    background: rgba(76,175,82,0.1);
    border: 1px solid rgba(76,175,82,0.3);
    border-radius: 20px;
    padding: 5px 14px;
    font-family: 'DM Mono', monospace;
    font-size: 0.72rem;
    color: #4caf52;
}

/* Chat messages */
.chat-container {
    background: #161b27;
    border: 1px solid #2a3148;
    border-radius: 12px;
    padding: 16px;
    min-height: 400px;
    max-height: 480px;
    overflow-y: auto;
    margin-bottom: 12px;
}
.msg-user {
    display: flex;
    justify-content: flex-end;
    margin-bottom: 12px;
    animation: fadeIn 0.2s ease;
}
.msg-bot {
    display: flex;
    justify-content: flex-start;
    margin-bottom: 12px;
    animation: fadeIn 0.2s ease;
}
@keyframes fadeIn {
    from { opacity: 0; transform: translateY(6px); }
    to   { opacity: 1; transform: none; }
}
.bubble-user {
    background: #1c2235;
    border: 1px solid #2a3148;
    border-radius: 10px 10px 2px 10px;
    padding: 10px 14px;
    max-width: 75%;
    color: #e8e2d4;
    font-size: 0.88rem;
    line-height: 1.55;
}
.bubble-bot {
    background: linear-gradient(135deg, #1e2a42, #192236);
    border: 1px solid #2d3d5e;
    border-radius: 10px 10px 10px 2px;
    padding: 10px 14px;
    max-width: 80%;
    color: #e8e2d4;
    font-size: 0.88rem;
    line-height: 1.6;
}
.avatar {
    width: 28px; height: 28px;
    border-radius: 50%;
    display: flex; align-items: center; justify-content: center;
    font-size: 13px;
    flex-shrink: 0;
    margin-top: 2px;
}
.avatar-user { background: #232a3e; color: #7a8099; margin-left: 8px; }
.avatar-bot  { background: rgba(200,169,110,0.12); color: #c8a96e; margin-right: 8px; }

/* Citation box */
.citation-box {
    background: #1c2235;
    border: 1px solid #2a3148;
    border-left: 3px solid #c8a96e;
    border-radius: 8px;
    padding: 12px 14px;
    font-family: 'DM Mono', monospace;
    font-size: 0.75rem;
    color: #e8e2d4;
    line-height: 1.7;
    white-space: pre-line;
}

/* Section labels */
.section-label {
    font-size: 0.68rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 1.5px;
    color: #c8a96e;
    margin-bottom: 8px;
    font-family: 'DM Mono', monospace;
}

/* Input area */
.stTextInput > div > div > input {
    background: #232a3e !important;
    border: 1px solid #2a3148 !important;
    border-radius: 10px !important;
    color: #e8e2d4 !important;
    font-family: 'DM Sans', sans-serif !important;
    font-size: 0.9rem !important;
    padding: 10px 16px !important;
}
.stTextInput > div > div > input:focus {
    border-color: #9a7d4e !important;
    box-shadow: 0 0 0 2px rgba(200,169,110,0.12) !important;
}

/* Buttons */
.stButton > button {
    background: #c8a96e !important;
    color: #0f1117 !important;
    border: none !important;
    border-radius: 10px !important;
    font-family: 'DM Sans', sans-serif !important;
    font-weight: 600 !important;
    font-size: 0.88rem !important;
    padding: 10px 24px !important;
    transition: all 0.2s ease !important;
    width: 100%;
}
.stButton > button:hover {
    background: #dbbe85 !important;
    transform: translateY(-1px) !important;
}

/* Sidebar suggestion buttons */
.sugg-btn > button {
    background: #1c2235 !important;
    color: #7a8099 !important;
    border: 1px solid #2a3148 !important;
    border-radius: 6px !important;
    font-size: 0.78rem !important;
    text-align: left !important;
    padding: 8px 12px !important;
    width: 100%;
}
.sugg-btn > button:hover {
    border-color: #9a7d4e !important;
    color: #e8e2d4 !important;
}

/* Metrics */
.metric-card {
    background: #1c2235;
    border: 1px solid #2a3148;
    border-radius: 10px;
    padding: 14px 16px;
    text-align: center;
    margin-bottom: 10px;
}
.metric-val { font-size: 1.4rem; font-weight: 600; color: #c8a96e; }
.metric-lbl { font-size: 0.72rem; color: #7a8099; margin-top: 3px; }

/* Dividers */
hr { border-color: #2a3148 !important; }

/* Scrollbar */
::-webkit-scrollbar { width: 5px; }
::-webkit-scrollbar-track { background: #161b27; }
::-webkit-scrollbar-thumb { background: #2a3148; border-radius: 3px; }
</style>
""", unsafe_allow_html=True)


# ── Session state initialization ──────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []          # [{role, content}]
if "citations" not in st.session_state:
    st.session_state.citations = ""
if "conversation" not in st.session_state:
    st.session_state.conversation = ConversationManager(max_turns=8)
if "vectorstore" not in st.session_state:
    st.session_state.vectorstore = None
if "index_built" not in st.session_state:
    st.session_state.index_built = False
if "suggested_query" not in st.session_state:
    st.session_state.suggested_query = ""


# ── Load / build vector store ─────────────────────────────────────────────────
@st.cache_resource(show_spinner="🔢 Loading vector index…")
def get_vectorstore():
    vs = load_vector_store(VECTOR_STORE_PATH)
    if vs is None:
        chunks = ingest_documents(DOCUMENTS_PATH)
        if chunks:
            from src.retrieval import build_vector_store
            vs = build_vector_store(chunks, VECTOR_STORE_PATH)
    return vs


vectorstore = get_vectorstore()
index_ready = vectorstore is not None

# Count chunks in index
chunk_count = 0
if index_ready:
    try:
        chunk_count = vectorstore.index.ntotal
    except Exception:
        chunk_count = "?"


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚖️ LegalMind")
    st.markdown("<hr>", unsafe_allow_html=True)

    # System status
    st.markdown('<div class="section-label">System Status</div>', unsafe_allow_html=True)
    if index_ready:
        st.success(f"✅ Ready — {chunk_count} chunks indexed")
    else:
        st.error("❌ Vector store not loaded")

    # Document stats
    st.markdown('<div class="section-label" style="margin-top:16px">Document Corpus</div>', unsafe_allow_html=True)
    docs = [f for f in os.listdir(DOCUMENTS_PATH) if f.endswith(('.txt', '.pdf'))]
    for d in docs:
        st.markdown(f"📄 `{d}`")

    st.markdown("<hr>", unsafe_allow_html=True)

    # Suggested questions
    st.markdown('<div class="section-label">💡 Suggested Questions</div>', unsafe_allow_html=True)
    suggestions = [
        "What is the notice period for termination?",
        "How many vacation days do employees get?",
        "What is the Professional plan price?",
        "How long is data kept after account deletion?",
        "Who owns IP created during employment?",
        "What is the SLA uptime guarantee?",
        "How are data breaches handled?",
        "What are the non-compete restrictions?",
    ]
    for s in suggestions:
        if st.button(s, key=f"sugg_{s[:20]}", use_container_width=True):
            st.session_state.suggested_query = s
            st.rerun()

    st.markdown("<hr>", unsafe_allow_html=True)

    # Clear chat
    if st.button("🗑️ Clear Conversation", use_container_width=True):
        st.session_state.messages = []
        st.session_state.citations = ""
        st.session_state.conversation.clear()
        st.session_state.suggested_query = ""
        st.rerun()

    # Tech info
    st.markdown('<div class="section-label" style="margin-top:8px">Stack</div>', unsafe_allow_html=True)
    for chip in ["LangChain", "FAISS", "Claude Sonnet 4", "Streamlit"]:
        st.markdown(
            f'<span style="background:#1c2235;border:1px solid #2a3148;border-radius:4px;'
            f'padding:2px 8px;font-size:11px;color:#7a8099;font-family:monospace;'
            f'margin-right:4px">{chip}</span>',
            unsafe_allow_html=True
        )


# ── Main area ─────────────────────────────────────────────────────────────────

# Header
st.markdown("""
<div class="header-banner">
  <div>
    <div class="header-title">⚖️ LegalMind</div>
    <div class="header-sub">AI-powered legal document assistant — answers grounded in your document library</div>
  </div>
  <div class="status-badge">🟢 RAG Active</div>
</div>
""", unsafe_allow_html=True)

# Two-column layout
col_chat, col_cite = st.columns([3, 2])

with col_chat:
    # ── Chat messages ──────────────────────────────────────────────────────────
    st.markdown('<div class="section-label">💬 Conversation</div>', unsafe_allow_html=True)

    # Render chat history
    chat_html = '<div class="chat-container" id="chat-box">'

    if not st.session_state.messages:
        chat_html += """
        <div class="msg-bot">
          <div class="avatar avatar-bot">⚖️</div>
          <div class="bubble-bot">
            Hello! I'm your legal document assistant. Ask me anything about the
            <strong>employment contract</strong>, <strong>privacy policy</strong>,
            or <strong>terms and conditions</strong>.
            All answers are strictly grounded in the document corpus with verifiable citations.
          </div>
        </div>"""
    else:
        for msg in st.session_state.messages:
            if msg["role"] == "user":
                chat_html += f"""
                <div class="msg-user">
                  <div class="bubble-user">{msg["content"]}</div>
                  <div class="avatar avatar-user">👤</div>
                </div>"""
            else:
                content = msg["content"].replace("\n", "<br>")
                chat_html += f"""
                <div class="msg-bot">
                  <div class="avatar avatar-bot">⚖️</div>
                  <div class="bubble-bot">{content}</div>
                </div>"""

    chat_html += '</div>'
    st.markdown(chat_html, unsafe_allow_html=True)

    # ── Input form ─────────────────────────────────────────────────────────────
    with st.form("chat_form", clear_on_submit=True):
        # Pre-fill from suggestion if clicked
        default_val = st.session_state.get("suggested_query", "")
        query = st.text_input(
            "Your question",
            value=default_val,
            placeholder="Ask a legal question based on the document library...",
            label_visibility="collapsed",
        )
        submitted = st.form_submit_button("Ask →", use_container_width=False)

    # Clear suggested query after use
    if st.session_state.suggested_query:
        st.session_state.suggested_query = ""

    # ── Handle submission ──────────────────────────────────────────────────────
    if submitted and query.strip():
        if not index_ready:
            st.error("Vector store not loaded. Please add documents and restart.")
        else:
            # Add user message
            st.session_state.messages.append({"role": "user", "content": query.strip()})

            # Generate response
            with st.spinner("🔍 Retrieving and generating…"):
                answer, citations, results = generate_response(
                    query=query.strip(),
                    vectorstore=vectorstore,
                    chat_history=st.session_state.conversation.get_history(),
                    top_k=TOP_K_RESULTS,
                )

            # Store
            st.session_state.messages.append({"role": "assistant", "content": answer})
            st.session_state.conversation.add_turn(query.strip(), answer)
            st.session_state.citations = citations

            st.rerun()


with col_cite:
    # ── Citations panel ────────────────────────────────────────────────────────
    st.markdown('<div class="section-label">📑 Sources & Citations</div>', unsafe_allow_html=True)

    cite_text = st.session_state.citations or "Citations will appear here after your first query."
    st.markdown(
        f'<div class="citation-box">{cite_text}</div>',
        unsafe_allow_html=True
    )

    # ── Conversation stats ─────────────────────────────────────────────────────
    st.markdown("<br>", unsafe_allow_html=True)
    st.markdown('<div class="section-label">📊 Session Stats</div>', unsafe_allow_html=True)

    turns = len(st.session_state.conversation)
    user_msgs = sum(1 for m in st.session_state.messages if m["role"] == "user")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(f"""
        <div class="metric-card">
          <div class="metric-val">{user_msgs}</div>
          <div class="metric-lbl">Questions Asked</div>
        </div>""", unsafe_allow_html=True)
    with c2:
        st.markdown(f"""
        <div class="metric-card">
          <div class="metric-val">{chunk_count}</div>
          <div class="metric-lbl">Chunks Indexed</div>
        </div>""", unsafe_allow_html=True)

    # ── How it works ───────────────────────────────────────────────────────────
    st.markdown("<br>", unsafe_allow_html=True)
    with st.expander("⚙️ How it works"):
        st.markdown("""
**RAG Pipeline:**
1. 📥 Documents loaded from `./documents/`
2. ✂️ Split into 800-char chunks (100 overlap)
3. 🔢 Embedded with TF-IDF + SVD (offline) or `all-MiniLM-L6-v2`
4. 🗄️ Stored in FAISS vector index
5. 🔍 Top-3 chunks retrieved per query
6. 🤖 Claude answers strictly from retrieved context
7. 📄 Citations shown with source + chunk reference
        """)