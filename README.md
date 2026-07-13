# 🩺 Med-Context AI — Clinical & Policy Navigator

Med-Context AI is a retrieval-augmented Q&A assistant for internal use by clinic administrators, nurses, and physicians. It answers questions about insurance policy manuals and clinical protocol documents by retrieving the most relevant passages from your own PDFs and grounding every answer in that retrieved text — with page-level citations and a code-side safety net that strips out any citation the model tries to fabricate.

Runs entirely for free with a local **Ollama** model, or can be pointed at the **Gemini API** for cloud inference and embeddings.

---

## Features

- **Retrieval-augmented generation (RAG)** — PDFs are chunked, embedded, and stored in a local ChromaDB vector store; each question retrieves the top-matching chunks before the LLM ever sees it.
- **Strict grounding** — the system prompt forbids outside knowledge, requires a `[Source: doc, Page N]` citation for every factual claim, and instructs the model to say "not addressed in this document" rather than imply denial when a topic is simply absent from the context.
- **Citation validation, not just trust** — `clean_answer()` checks every citation the model produces against the chunks that were *actually* retrieved. Citations that don't match are stripped out and the response is flagged, so hallucinated sources never reach the user silently.
- **Clinical/coverage safety guardrails** — the prompt requires the model to decline clinical judgment calls (recommending a clinician instead) and to frame coverage answers as "per the document" rather than a final decision.
- **Two interfaces** — a terminal chat loop (`agent.py`) and a full Streamlit web UI (`streamlit_app.py`) with drag-and-drop PDF upload.
- **Pluggable backend** — swap between free local inference/embeddings (Ollama + MiniLM) and cloud (Gemini chat + Gemini embeddings) with one environment variable.
- **Persistent, backend-aware storage** — documents are saved to disk in ChromaDB and survive restarts; local and Gemini embeddings are kept in separate collections automatically, since they live in different vector spaces and can't be mixed.

---

## Project structure

| File | Purpose |
|---|---|
| `agent.py` | Terminal chat loop: retrieves chunks, builds the grounded prompt, calls the LLM, validates citations |
| `streamlit_app.py` | Web UI: PDF upload + ingestion + chat, using the same retrieval/grounding/citation logic as `agent.py` |
| `ingest.py` | One-time (or as-needed) batch ingestion of PDFs from a local `documents/` folder |
| `llm_backend.py` | The only file that knows the difference between "local" and "gemini" — exposes `get_embedder()` and `chat()` |
| `prompts.py` | Shared system prompt and "not found" phrase list, so `agent.py` and `streamlit_app.py` never drift out of sync |
| `config.py` | Backend toggle, model names, storage folder/collection naming |
| `requirements.txt` | Python dependencies |

---

## How it works

1. **Ingestion** (`ingest.py` or the Streamlit sidebar uploader): PDFs are read page-by-page with `pypdf`, and each page's text is split into ~800-character chunks with 150-character overlap (so sentences aren't cut in half at chunk boundaries). Each chunk is embedded and stored in ChromaDB along with its source filename and page number.

2. **Retrieval** (`retrieve_chunks`): when a question comes in, the top 3 most similar chunks are pulled from ChromaDB, each carrying its original source document and page number.

3. **Grounded prompting** (`build_prompt` + `SYSTEM_PROMPT` in `prompts.py`): the retrieved chunks are formatted into a `CONTEXT` block, and the system prompt instructs the model to answer *only* from that context, cite every claim as `[Source: <document>, Page <page>]`, and explicitly avoid inventing sources, treating absence-of-topic as denial, or making clinical/coverage decisions final.

4. **Citation validation** (`clean_answer`): after the model responds —
   - If the answer indicates the info wasn't found, any citation tag is stripped (models sometimes attach one out of habit even when saying "I don't know").
   - Otherwise, every `[Source: ..., Page ...]` citation is checked against the set of chunks that were actually retrieved. Any citation referencing a document/page that was never given to the model is removed, and a note is appended flagging that a fabricated citation was caught — so hallucinations are visible, not silently trusted.

5. **Response** is returned to the terminal or rendered in the Streamlit chat window.

---

## Setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

`requirements.txt` includes `chromadb`, `pypdf`, and `streamlit` always, plus `ollama` + `sentence-transformers` for local mode and `google-generativeai` for Gemini mode — install whichever backend(s) you plan to use.

### 2. Choose a backend

**Option A — Local (default, free, no API key, fully offline)**

Install [Ollama](https://ollama.com/download), then pull the chat model:

```bash
ollama pull llama3.1
```

Embeddings run locally via `sentence-transformers` (`all-MiniLM-L6-v2`) — no separate download step needed beyond the pip install; the model downloads automatically on first use.

No environment variables needed — `config.py` defaults to local mode.

**Option B — Gemini API (cloud, faster, small per-token cost)**

Get a free key from [Google AI Studio](https://aistudio.google.com/apikey), then set:

```bash
export LLM_BACKEND=gemini
export GEMINI_API_KEY=your_key_here
```

On Windows (PowerShell):

```powershell
$env:LLM_BACKEND="gemini"
$env:GEMINI_API_KEY="your_key_here"
```

Gemini mode uses `gemini-flash-latest` for chat (an auto-updating alias to Google's current flash model) and `models/gemini-embedding-001` for embeddings.

> **Note:** Google retires Gemini model versions on a rolling basis. If a model name ever 404s, check the current list at [ai.google.dev/gemini-api/docs/models](https://ai.google.dev/gemini-api/docs/models) and update `GEMINI_MODEL`/`GEMINI_EMBED_MODEL` in `config.py` — nothing else in the code needs to change.

> **Important:** Local (MiniLM) and Gemini embeddings live in different vector spaces and can't be mixed. `config.py` handles this automatically by naming the ChromaDB collection `policy_docs_{LLM_BACKEND}`, so switching backends never corrupts existing data — it just starts (or reuses) a separate library for that backend.

### 3. Add your documents

**Batch mode:** create a `documents/` folder in the project root and drop your PDFs in it, then run:

```bash
python ingest.py
```

**Or** skip this and upload PDFs directly through the Streamlit sidebar (see below) — both paths write to the same on-disk ChromaDB store, so documents ingested either way are visible everywhere.

---

## Usage

### Web UI (recommended)

```bash
streamlit run streamlit_app.py
```

1. **Upload documents** — drag one or more PDFs into the sidebar and click "Process documents." Chunk count updates live and persists across restarts.
2. **Ask a question** — type into the chat box. The assistant retrieves relevant chunks, answers strictly from them, and shows citations inline.
3. **Clear all documents** — wipes the active backend's collection if you want to start fresh.

### Terminal

```bash
python ingest.py    # once, or whenever you add PDFs to documents/
python agent.py      # interactive Q&A loop; type 'quit' to exit
```

---

## Configuration reference (`config.py`)

| Setting | Default | Description |
|---|---|---|
| `LLM_BACKEND` | `"local"` | `"local"` (Ollama + MiniLM) or `"gemini"` (Gemini chat + embeddings); set via `LLM_BACKEND` env var |
| `OLLAMA_MODEL` | `"llama3.1"` | Local chat model name |
| `GEMINI_API_KEY` | `""` | Required if `LLM_BACKEND="gemini"`; set via `GEMINI_API_KEY` env var |
| `GEMINI_MODEL` | `"gemini-flash-latest"` | Auto-updating Gemini chat alias |
| `GEMINI_EMBED_MODEL` | `"models/gemini-embedding-001"` | Gemini embedding model |
| `DB_FOLDER` | `"chroma_db"` | On-disk ChromaDB storage location |
| `COLLECTION_NAME` | `"policy_docs_{LLM_BACKEND}"` | Backend-specific collection name (keeps local/Gemini embeddings separate) |

Other tunables (in `agent.py` / `ingest.py` / `streamlit_app.py`):

| Setting | Default | Description |
|---|---|---|
| `TOP_K` | `3` | Number of chunks retrieved per question |
| `CHUNK_SIZE` | `800` | Characters per chunk |
| `CHUNK_OVERLAP` | `150` | Overlap between consecutive chunks |

---

## Safety design

The system prompt (`prompts.py`) enforces several guardrails specific to a clinical/policy context:

- **Context-only answers** — no outside knowledge, ever.
- **Mandatory citations** for factual claims, but *never* a fabricated one — the model is told explicitly not to invent a document, section, or page number it wasn't given.
- **Gap ≠ denial** — if a topic isn't in the retrieved context, the model must say it's "not addressed in this document," never "not covered" or "denied," to avoid implying a false coverage decision.
- **No final clinical or coverage determinations** — clinical questions are redirected to a licensed clinician; ambiguous coverage questions are redirected to the insurer, framed as "per the document, the stated policy is..." rather than a guaranteed outcome.
- **Code-side citation validation** — even if the model ignores instructions and cites something it wasn't given, `clean_answer()` catches and removes it, appending a visible warning rather than letting a hallucinated source pass through unflagged.

---

## Notes & limitations

- **Text-based PDFs only** — `pypdf` extracts text directly; scanned/image-only PDFs will yield no text and are skipped (`ingest.py` will warn if no text is found at all).
- **This is a decision-support tool, not a source of final clinical or coverage decisions** — see the safety design above. Answers should be verified against the source document and, where relevant, a licensed clinician or the insurer directly.
- Switching `LLM_BACKEND` mid-project doesn't lose data — it just points to a separate collection, so you may need to re-ingest documents under the new backend if you want them queryable there too.
- The Streamlit app and `ingest.py`/`agent.py` share the same `chroma_db` folder and collection naming, so documents added through either path are visible in both.

---

## Requirements

- Python 3.9+
- `chromadb`, `pypdf`, `streamlit`
- `ollama` + `sentence-transformers` (for local mode) — plus the [Ollama](https://ollama.com/download) application installed and running
- `google-generativeai` (for Gemini mode) — plus a free API key from [Google AI Studio](https://aistudio.google.com/apikey)
