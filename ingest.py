"""
ingest.py
Reads PDFs from ./documents, splits them into chunks, embeds them,
and stores them in a local ChromaDB collection.

Run this ONCE (or whenever you add new documents):
    python ingest.py
"""

import os
import chromadb
from chromadb.utils import embedding_functions
from pypdf import PdfReader

DOCS_FOLDER = "documents"
DB_FOLDER = "chroma_db"
COLLECTION_NAME = "policy_docs"
CHUNK_SIZE = 800        # characters per chunk (rough, simple splitting)
CHUNK_OVERLAP = 150     # overlap so we don't cut a sentence in half


def load_pdf_text_by_page(filepath):
    """Returns a list of (page_number, page_text) tuples."""
    reader = PdfReader(filepath)
    pages = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        if text.strip():
            pages.append((i + 1, text))  # page numbers start at 1
    return pages


def chunk_text(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """Simple sliding-window chunker."""
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks


def main():
    # Free, local embedding model — no API key, no cost
    embedder = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2"
    )

    client = chromadb.PersistentClient(path=DB_FOLDER)
    collection = client.get_or_create_collection(
        name=COLLECTION_NAME, embedding_function=embedder
    )

    if not os.path.isdir(DOCS_FOLDER):
        print(f"Create a '{DOCS_FOLDER}' folder and put your PDFs in it, then rerun.")
        return

    ids, texts, metadatas = [], [], []
    chunk_counter = 0

    for filename in os.listdir(DOCS_FOLDER):
        if not filename.lower().endswith(".pdf"):
            continue
        filepath = os.path.join(DOCS_FOLDER, filename)
        print(f"Processing {filename}...")

        for page_num, page_text in load_pdf_text_by_page(filepath):
            for chunk in chunk_text(page_text):
                chunk_counter += 1
                ids.append(f"chunk_{chunk_counter}")
                texts.append(chunk)
                metadatas.append({"source": filename, "page": page_num})

    if not texts:
        print("No text found. Check your PDFs are text-based (not scanned images).")
        return

    collection.add(ids=ids, documents=texts, metadatas=metadatas)
    print(f"Done. Stored {len(texts)} chunks from your documents into '{DB_FOLDER}'.")


if __name__ == "__main__":
    main()
