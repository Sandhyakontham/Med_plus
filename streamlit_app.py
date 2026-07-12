"""
streamlit_app.py
UI for the Med-Context AI agent: upload PDFs, they get ingested automatically,
then ask questions in a chat interface. Uses whichever backend is set in
config.py (local Ollama, or Gemini API) -- same retrieval + grounded prompt
+ citation-validation logic as agent.py.

Setup (same as agent.py):
    pip install -r requirements.txt
    Local mode:  ollama pull llama3.1
    Gemini mode: export LLM_BACKEND=gemini
                 export GEMINI_API_KEY=your_key_here

Run:
    streamlit run streamlit_app.py

Storage is persistent -- documents are saved to the same 'chroma_db' folder
that ingest.py uses, so uploads survive app restarts and are shared with
anything ingested via ingest.py.
"""

import os
import re
import tempfile

import streamlit as st
import chromadb
from pypdf import PdfReader

import config
import llm_backend
from prompts import SYSTEM_PROMPT, NOT_FOUND_PHRASES

CHUNK_SIZE = 800
CHUNK_OVERLAP = 150
TOP_K = 3


# ---------- Ingestion helpers ----------
def load_pdf_text_by_page(filepath):
    reader = PdfReader(filepath)
    pages = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        if text.strip():
            pages.append((i + 1, text))
    return pages


def chunk_text(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks


@st.cache_resource
def get_embedder():
    # Cached so the embedding model/client only initializes once per session
    return llm_backend.get_embedder()


def get_collection():
    """
    Persistent collection stored on disk in the same 'chroma_db' folder that
    ingest.py writes to (same collection name too), so:
      - documents survive app restarts
      - anything ingested via ingest.py shows up here too, and vice versa
    """
    client = chromadb.PersistentClient(path=config.DB_FOLDER)
    return client.get_or_create_collection(
        name=config.COLLECTION_NAME, embedding_function=get_embedder()
    )


def clear_collection():
    """Deletes all stored chunks for the active backend's collection."""
    client = chromadb.PersistentClient(path=config.DB_FOLDER)
    try:
        client.delete_collection(name=config.COLLECTION_NAME)
    except Exception:
        pass  # collection may not exist yet -- fine
    return get_collection()


def ingest_uploaded_files(uploaded_files, collection):
    ids, texts, metadatas = [], [], []
    chunk_counter = 0

    with tempfile.TemporaryDirectory() as tmpdir:
        for uploaded_file in uploaded_files:
            filepath = os.path.join(tmpdir, uploaded_file.name)
            with open(filepath, "wb") as f:
                f.write(uploaded_file.getbuffer())

            for page_num, page_text in load_pdf_text_by_page(filepath):
                for chunk in chunk_text(page_text):
                    chunk_counter += 1
                    ids.append(f"chunk_{chunk_counter}")
                    texts.append(chunk)
                    metadatas.append({"source": uploaded_file.name, "page": page_num})

    if texts:
        collection.add(ids=ids, documents=texts, metadatas=metadatas)
    return chunk_counter


# ---------- Agent logic ----------
def retrieve_chunks(collection, question, top_k=TOP_K):
    results = collection.query(query_texts=[question], n_results=top_k)
    chunks = []
    for text, meta in zip(results["documents"][0], results["metadatas"][0]):
        chunks.append({"text": text, "source": meta["source"], "page": meta["page"]})
    return chunks


def build_prompt(question, chunks):
    context_block = "\n\n".join(
        f'[Source: {c["source"]}, Page {c["page"]}]\n"{c["text"]}"' for c in chunks
    )
    return f"CONTEXT:\n{context_block}\n\nQUESTION:\n{question}\n"


def clean_answer(answer, chunks):
    if any(phrase in answer.lower() for phrase in NOT_FOUND_PHRASES):
        answer = re.sub(r'\[Source:.*?\]', '', answer).strip()
        answer = re.sub(r'\s{2,}', ' ', answer)
        return answer

    valid_sources = {(c["source"], str(c["page"])) for c in chunks}
    fabricated_found = False

    def check_citation(match):
        nonlocal fabricated_found
        cited_source = match.group(1).strip()
        cited_page = match.group(2).strip()
        if (cited_source, cited_page) not in valid_sources:
            fabricated_found = True
            return ""
        return match.group(0)

    citation_pattern = r'\[Source:\s*([^,]+),\s*Page\s*([^\]]+)\]'
    answer = re.sub(citation_pattern, check_citation, answer)
    answer = re.sub(r'\s{2,}', ' ', answer).strip()

    if fabricated_found:
        answer += ("\n\n*Note: The model referenced a source that wasn't in the "
                    "retrieved documents. That citation was removed -- verify this "
                    "answer manually.*")
    return answer


def ask_agent(collection, question):
    chunks = retrieve_chunks(collection, question)
    if not chunks:
        return "No relevant documents found. Upload and process a PDF first."

    user_prompt = build_prompt(question, chunks)
    raw_answer = llm_backend.chat(SYSTEM_PROMPT, user_prompt)
    return clean_answer(raw_answer, chunks)


# ---------- Streamlit UI ----------
st.set_page_config(page_title="Med-Context AI", page_icon="🩺")
st.title("🩺 Med-Context AI — Policy Navigator")
st.caption("Upload policy/protocol PDFs, then ask questions.")

if config.LLM_BACKEND == "gemini" and not config.GEMINI_API_KEY:
    st.error(
        "LLM_BACKEND is set to 'gemini' but GEMINI_API_KEY is missing. "
        "Set it as an environment variable and restart the app."
    )
    st.stop()

badge = "☁️ Gemini API" if config.LLM_BACKEND == "gemini" else "💻 Local (Ollama)"
st.caption(f"Backend: {badge}")

if "collection" not in st.session_state:
    st.session_state.collection = get_collection()
if "doc_count" not in st.session_state:
    st.session_state.doc_count = st.session_state.collection.count()
if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.header("1. Upload documents")
    uploaded_files = st.file_uploader(
        "Upload one or more PDFs", type=["pdf"], accept_multiple_files=True
    )
    if st.button("Process documents", disabled=not uploaded_files):
        with st.spinner("Reading, chunking, and embedding your PDFs..."):
            n_chunks = ingest_uploaded_files(uploaded_files, st.session_state.collection)
            st.session_state.doc_count += n_chunks
        st.success(f"Processed. {n_chunks} chunks added (total: {st.session_state.doc_count}).")

    if st.session_state.doc_count > 0:
        st.info(f"📚 {st.session_state.doc_count} chunks loaded and ready to query "
                f"(saved to disk -- persists across restarts).")
    else:
        st.warning("No documents processed yet.")

    st.divider()
    if st.button("Clear all documents"):
        st.session_state.collection = clear_collection()
        st.session_state.doc_count = 0
        st.session_state.messages = []
        st.rerun()

st.header("2. Ask a question")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

if question := st.chat_input("e.g. Does this plan cover physical therapy after knee surgery?"):
    if st.session_state.doc_count == 0:
        st.error("Upload and process at least one PDF first (see sidebar).")
    else:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                answer = ask_agent(st.session_state.collection, question)
            st.markdown(answer)
        st.session_state.messages.append({"role": "assistant", "content": answer})
