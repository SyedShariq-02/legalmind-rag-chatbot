"""
src/retrieval.py - Embedding generation, FAISS vector store, and semantic retrieval
"""
import os
import sys
import pickle
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from typing import List, Tuple
from langchain_core.documents import Document

from config.config import EMBEDDING_MODEL, VECTOR_STORE_PATH, TOP_K_RESULTS


class _LocalTFIDFEmbeddings:
    """
    Local TF-IDF + SVD (LSA) embeddings. No internet required.
    Bigrams, 8000 features, 256-dim SVD, L2 normalized.
    """
    def __init__(self, n_components=256):
        self.n_components = n_components
        self._pipeline = None
        self._fitted = False

    def _normalize(self, m):
        import numpy as np
        norms = np.linalg.norm(m, axis=1, keepdims=True)
        return m / np.where(norms == 0, 1, norms)

    def _fit(self, texts):
        import numpy as np
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.decomposition import TruncatedSVD
        from sklearn.pipeline import Pipeline
        self._pipeline = Pipeline([
            ('tfidf', TfidfVectorizer(ngram_range=(1,2), max_features=8000,
                                      sublinear_tf=True, min_df=1)),
            ('svd', TruncatedSVD(
                n_components=min(self.n_components, len(texts)-1), random_state=42)),
        ])
        vecs = self._pipeline.fit_transform(texts)
        self._fitted = True
        return self._normalize(vecs)

    def embed_documents(self, texts):
        return self._fit(texts).tolist()

    def embed_query(self, text):
        if not self._fitted:
            return self._fit([text])[0].tolist()
        from sklearn.pipeline import Pipeline
        vecs = self._pipeline.transform([text])
        return self._normalize(vecs)[0].tolist()

    def __call__(self, text):
        return self.embed_query(text)


def _get_embeddings():
    try:
        from langchain_community.embeddings import HuggingFaceEmbeddings
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            emb = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL,
                                         model_kwargs={"device": "cpu"},
                                         encode_kwargs={"normalize_embeddings": True})
        emb.embed_query("test")
        return emb
    except Exception:
        pass
    return _LocalTFIDFEmbeddings()


def build_vector_store(chunks: List[Document], save_path: str = VECTOR_STORE_PATH):
    from langchain_community.vectorstores import FAISS
    print("\n" + "="*50 + "\n🔢 VECTOR INDEXING\n" + "="*50)
    print(f"\n  📐 Embedding model: {EMBEDDING_MODEL}")
    emb = _get_embeddings()
    is_local = isinstance(emb, _LocalTFIDFEmbeddings)
    if is_local:
        print("  ℹ️  Using local TF-IDF+SVD embeddings (offline mode)")
    print(f"  🏗️  Indexing {len(chunks)} chunks...")
    texts = [c.page_content for c in chunks]
    metas = [c.metadata for c in chunks]
    vecs = emb.embed_documents(texts)
    vs = FAISS.from_embeddings(list(zip(texts, vecs)), embedding=emb, metadatas=metas)
    os.makedirs(save_path, exist_ok=True)
    vs.save_local(save_path)
    if is_local:
        # Pickle only the sklearn pipeline (pickleable), not the wrapper with module refs
        with open(os.path.join(save_path, "tfidf_pipeline.pkl"), "wb") as f:
            pickle.dump(emb._pipeline, f)
        with open(os.path.join(save_path, "use_local.flag"), "w") as f:
            f.write("1")
    print(f"  💾 Saved to: {save_path}")
    return vs


def load_vector_store(save_path: str = VECTOR_STORE_PATH):
    from langchain_community.vectorstores import FAISS
    if not os.path.exists(save_path):
        return None

    flag_path = os.path.join(save_path, "use_local.flag")
    pipeline_path = os.path.join(save_path, "tfidf_pipeline.pkl")

    if os.path.exists(flag_path) and os.path.exists(pipeline_path):
        emb = _LocalTFIDFEmbeddings()
        with open(pipeline_path, "rb") as f:
            emb._pipeline = pickle.load(f)
        emb._fitted = True
    else:
        emb = _get_embeddings()

    vs = FAISS.load_local(save_path, emb, allow_dangerous_deserialization=True)
    print(f"  ✅ Vector store loaded from: {save_path}")
    return vs


def retrieve_chunks(query: str, vectorstore, top_k: int = TOP_K_RESULTS):
    return vectorstore.similarity_search_with_score(query, k=top_k)


def format_context_for_llm(results) -> str:
    parts = []
    for i, (doc, _) in enumerate(results, 1):
        src = doc.metadata.get("source", "unknown")
        idx = doc.metadata.get("chunk_index", "?")
        parts.append(f"[CHUNK {i} | {src} | chunk #{idx}]\n{doc.page_content.strip()}")
    return "\n\n---\n\n".join(parts)


def format_citations(results) -> str:
    lines = []
    for i, (doc, score) in enumerate(results, 1):
        src = doc.metadata.get("source", "unknown")
        idx = doc.metadata.get("chunk_index", "?")
        tot = doc.metadata.get("total_chunks", "?")
        sim = max(0.0, 1.0 - float(score))
        lines.append(f"📄 [{i}] {src} — Chunk #{idx}/{tot} (relevance: {sim:.2f})")
    return "\n".join(lines)
