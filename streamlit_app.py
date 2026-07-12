"""
streamlit_app.py
UI for the Med-Context AI agent: upload PDFs, they get ingested automatically,
then ask questions in a chat interface. Reuses the same retrieval + grounded
prompt + citation-validation logic from ingest.py / agent.py.

Setup (same as before, plus one more package):
    pip install -r requirements.txt
    ollama pull llama3.1

Run:
    streamlit run streamlit_app.py
"""

import os
import re
import tempfile

import streamlit as st
import chromadb
from chromadb.utils import embedding_functions
from pypdf import PdfReader
import ollama

# ---------- Config ----------
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150
TOP_K = 3
OLLAMA_MODEL = "llama3.1"

SYSTEM_PROMPT = """You are the Med-Context AI Clinical & Policy Navigator, an internal
assistant used by clinic administrators, nurses, and physicians to find specific
information inside insurance policy manuals and clinical protocol documents.

RULES:
1. Answer using ONLY the context provided below. Do not use outside knowledge.
2. Cite every factual claim as [Source: <document>, Page <page>] -- but ONLY when
   stating something actually found in the context.
3. If the context does not contain the answer, say so in ONE short sentence and
   STOP. Do not cite a page, do not mention unrelated topics that ARE in the
   context, and do not pad the answer with other coverage details.
4. If the question asks for a clinical judgment, diagnosis, or treatment decision,
   decline and recommend the user consult a licensed clinician. For coverage
   questions the context doesn't answer, recommend contacting the insurer directly
   -- not a clinician.
5. Never state a coverage/eligibility decision as final -- frame it as "per the
   document, the stated policy is..." since real outcomes depend on the specific
   claim and insurer adjudication.
6. Be concise. Lead with the direct answer, then supporting detail, then citations.
7. NEVER invent, guess, or reference a document name, section, or page number that
   was not explicitly given to you in the CONTEXT block below. Only cite documents
   that appear verbatim in the CONTEXT. If you are not certain a source appeared in
   the CONTEXT, do not cite it.
8. Absence of a topic in the context means "not addressed in this document,"
   NOT "not covered" or "denied." Never phrase a gap in the retrieved context
   as a coverage denial. Say something is "not mentioned in the retrieved
   sections" rather than "not covered" or "no coverage."

EXAMPLE -- correct behavior when the answer isn't in the context:
Question: "Does this plan cover dental implants?"
Correct answer: "Dental implants are not mentioned in the retrieved sections of
this document. Please contact BlueShield directly for dental coverage details."
(Notice: no citation, no mention of unrelated topics like physical therapy.)
"""

NOT_FOUND_PHRASES = [
    "not mentioned", "unable to determine", "cannot provide",
    "not covered in", "no information", "not found in the context",
    "does not mention", "isn't mentioned", "is not specified",
    "cannot confirm", "not specified", "no coverage",
]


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
    # Cached so the model only loads once per app session, not per rerun
    return embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2"
    )


def get_fresh_collection():
    """A new in-memory collection per session -- clears when you restart the app."""
    client = chromadb.Client()
    return client.get_or_create_collection(
        name="policy_docs", embedding_function=get_embedder()
    )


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
    response = ollama.chat(
        model=OLLAMA_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
    )
    return clean_answer(response["message"]["content"], chunks)


# ---------- Streamlit UI ----------
st.set_page_config(page_title="Med-Context AI", page_icon="🩺")
st.title("🩺 Med-Context AI — Policy Navigator")
st.caption("Upload policy/protocol PDFs, then ask questions. Runs locally via Ollama -- no API key, no cloud cost.")

if "collection" not in st.session_state:
    st.session_state.collection = get_fresh_collection()
if "doc_count" not in st.session_state:
    st.session_state.doc_count = 0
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
        st.info(f"📚 {st.session_state.doc_count} chunks loaded and ready to query.")
    else:
        st.warning("No documents processed yet.")

    st.divider()
    if st.button("Clear all documents"):
        st.session_state.collection = get_fresh_collection()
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
