"""
build_index.py - Run this once to ingest documents and build the vector store
Usage: python build_index.py
"""
import sys
import os
sys.path.insert(0, os.path.dirname(__file__))

from src.ingestion import ingest_documents
from src.retrieval import build_vector_store
from config.config import DOCUMENTS_PATH, VECTOR_STORE_PATH


def main():
    print("╔══════════════════════════════════════════════╗")
    print("║    Legal RAG Chatbot — Index Builder         ║")
    print("╚══════════════════════════════════════════════╝")

    # Step 1: Ingest and chunk documents
    chunks = ingest_documents(DOCUMENTS_PATH)

    if not chunks:
        print("\n❌ No chunks created. Please add documents to the ./documents/ folder.")
        sys.exit(1)

    # Step 2: Build and save vector store
    vectorstore = build_vector_store(chunks, VECTOR_STORE_PATH)

    print("\n" + "=" * 50)
    print("✅ Index built successfully!")
    print(f"   Documents processed: {len(set(c.metadata['source'] for c in chunks))}")
    print(f"   Total chunks indexed: {len(chunks)}")
    print(f"   Vector store saved to: {VECTOR_STORE_PATH}")
    print("\nNow run: python app.py")
    print("=" * 50)


if __name__ == "__main__":
    main()
