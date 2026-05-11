"""
src/ingestion.py - Document loading, text extraction, and chunking
"""
import os
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from typing import List
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from config.config import CHUNK_SIZE, CHUNK_OVERLAP, DOCUMENTS_PATH


def load_text_file(filepath: str) -> str:
    """Load plain text file."""
    with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()


def load_pdf_file(filepath: str) -> str:
    """Load and extract text from a PDF file."""
    try:
        from pypdf import PdfReader
        reader = PdfReader(filepath)
        text_parts = []
        for page_num, page in enumerate(reader.pages, 1):
            text = page.extract_text()
            if text:
                text_parts.append(f"[Page {page_num}]\n{text}")
        return "\n\n".join(text_parts)
    except Exception as e:
        print(f"  ⚠️  Could not read PDF {filepath}: {e}")
        return ""


def load_documents_from_folder(folder_path: str = DOCUMENTS_PATH) -> List[Document]:
    """
    Load all .txt and .pdf documents from the specified folder.
    Returns a list of LangChain Document objects with metadata.
    """
    documents = []
    folder_path = os.path.abspath(folder_path)

    if not os.path.exists(folder_path):
        os.makedirs(folder_path, exist_ok=True)
        print(f"  📁 Created documents folder: {folder_path}")
        return documents

    supported_extensions = {".txt", ".pdf"}
    files_found = [
        f for f in os.listdir(folder_path)
        if os.path.splitext(f)[1].lower() in supported_extensions
    ]

    if not files_found:
        print(f"  ⚠️  No .txt or .pdf files found in {folder_path}")
        return documents

    for filename in sorted(files_found):
        filepath = os.path.join(folder_path, filename)
        ext = os.path.splitext(filename)[1].lower()

        print(f"  📄 Loading: {filename}")
        try:
            if ext == ".txt":
                text = load_text_file(filepath)
            elif ext == ".pdf":
                text = load_pdf_file(filepath)
            else:
                continue

            if text.strip():
                doc = Document(
                    page_content=text,
                    metadata={
                        "source": filename,
                        "filepath": filepath,
                        "file_type": ext,
                    }
                )
                documents.append(doc)
                print(f"     ✅ {len(text):,} characters extracted")
            else:
                print(f"     ⚠️  Empty content, skipped")

        except Exception as e:
            print(f"     ❌ Error loading {filename}: {e}")

    print(f"\n  📚 Total documents loaded: {len(documents)}")
    return documents


def chunk_documents(documents: List[Document]) -> List[Document]:
    """
    Split documents into overlapping chunks using RecursiveCharacterTextSplitter.

    Strategy:
    - RecursiveCharacterTextSplitter tries to split on paragraph breaks (\n\n),
      then newlines (\n), then spaces — preserving semantic coherence.
    - Chunk size: 800 chars (~200 tokens) balances context richness vs precision.
    - Overlap: 100 chars prevents losing context at chunk boundaries.
    - Each chunk gets enriched metadata: source, chunk index, char offsets.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,
        add_start_index=True,
    )

    all_chunks: List[Document] = []

    for doc in documents:
        chunks = splitter.split_documents([doc])
        for i, chunk in enumerate(chunks):
            chunk.metadata["chunk_index"] = i + 1
            chunk.metadata["total_chunks"] = len(chunks)
            chunk.metadata["char_start"] = chunk.metadata.get("start_index", 0)
            all_chunks.append(chunk)
        print(f"  ✂️  {doc.metadata['source']} → {len(chunks)} chunks")

    print(f"\n  🔢 Total chunks created: {len(all_chunks)}")
    return all_chunks


def ingest_documents(folder_path: str = DOCUMENTS_PATH) -> List[Document]:
    """Full ingestion pipeline: load → chunk → return."""
    print("\n" + "=" * 50)
    print("📥 DOCUMENT INGESTION")
    print("=" * 50)

    print("\n[1/2] Loading documents...")
    docs = load_documents_from_folder(folder_path)
    if not docs:
        return []

    print("\n[2/2] Chunking documents...")
    chunks = chunk_documents(docs)

    return chunks
