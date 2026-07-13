[# Med-Context AI (POC)

A RAG-based assistant that lets clinic staff ask natural-language questions
against insurance policy manuals and clinical protocol PDFs, with every
answer grounded in and cited back to the specific document and page it came
from -- so nothing gets stated without a traceable source.

## What's in here

| File | What it does |
|---|---|
| `ingest.py` | Reads PDFs from a `documents/` folder, chunks and embeds them, stores them in ChromaDB |
| `agent.py` | Command-line Q&A -- ask questions, get grounded + cited answers |
| `streamlit_app.py` | Web UI -- upload PDFs, ask questions in a chat interface |
| `config.py` | Settings -- switch between local (Ollama) and Gemini API here |
| `llm_backend.py` | Routes embedding + chat calls to whichever backend `config.py` selects |
| `prompts.py` | Shared system prompt and safety rules used by both `agent.py` and `streamlit_app.py` |

## Important -- bring your own documents

This project ships with **no PDFs and no pre-built database**. That's
intentional -- policy/clinical documents can contain real, sensitive
content, so nothing document-related is included in this repo. You'll add
your own PDFs locally after cloning (see Setup below).

## Setup (one-time)

**1. Clone the repo:**
```bash
git clone <this-repo-url>
cd <repo-folder>
```

**2. Install dependencies:**
```bash
pip install -r requirements.txt
```

**3. Choose a backend -- pick ONE:**

**Option A: Local (free, no API key, slower, needs Ollama)**
```bash
# Install Ollama from https://ollama.com/download, then:
ollama pull llama3.1
```
Nothing else to configure -- this is the default.

**Option B: Gemini API (free tier available, faster, needs a key)**

Get a free key from **https://aistudio.google.com/apikey** specifically
(not Google Cloud Console -- that requires extra setup). A valid key
always starts with `AIzaSy`. Then set two environment variables.

Windows (PowerShell) -- makes it permanent:
```powershell
[System.Environment]::SetEnvironmentVariable("LLM_BACKEND", "gemini", "User")
[System.Environment]::SetEnvironmentVariable("GEMINI_API_KEY", "your_real_key_here", "User")
```
Close and reopen PowerShell after this so it takes effect. Verify with:
```powershell
[System.Environment]::GetEnvironmentVariable("GEMINI_API_KEY", "User")
```

Mac/Linux (bash/zsh) -- add to `~/.bashrc` or `~/.zshrc` to make it permanent:
```bash
export LLM_BACKEND=gemini
export GEMINI_API_KEY=your_real_key_here
```

**4. Add your documents:**
```bash
mkdir documents
# copy your PDFs into the documents/ folder
```

## Run it

**Ingest your PDFs (run once, or whenever you add new documents):**
```bash
python ingest.py
```

**Command-line version:**
```bash
python agent.py
```

**Web UI version:**
```bash
streamlit run streamlit_app.py
```
Storage is persistent -- documents you ingest or upload stay in the local
`chroma_db/` folder and survive restarts.

## Notes

- `config.py`, `llm_backend.py`, and `prompts.py` are required by every
  script -- don't delete them.
- Local (MiniLM) and Gemini embeddings are **not compatible** with each
  other -- switching `LLM_BACKEND` means re-running `python ingest.py` so
  the new backend has its own set of embeddings to search against.
- Model names in `config.py` may need updating over time -- Google
  periodically retires older model versions. If you get a 404 or "model
  not found" error, check `config.py`'s comments for where to look.
- Never commit real policy/clinical PDFs or the `chroma_db/` folder to a
  public repo -- see `.gitignore`, which excludes both by default.
](https://github.com/Sandhyakontham/fin_audit)
