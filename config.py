"""
config.py
Single place to toggle between free local mode (Ollama) and cloud mode (Gemini API).

Local mode (default):
    - No API key, no cost, fully offline.
    - Slower, especially on CPU-only machines.

Gemini mode:
    - Needs a free API key from https://aistudio.google.com/apikey
    - Fast, small per-token cost, needs internet.
    - Matches the LLM originally specified in the project docs (Gemini 1.5 Flash).

Switch by setting environment variables before you run anything, e.g. (Mac/Linux):
    export LLM_BACKEND=gemini
    export GEMINI_API_KEY=your_key_here

Or on Windows (PowerShell):
    $env:LLM_BACKEND="gemini"
    $env:GEMINI_API_KEY="your_key_here"

If you don't set these, it defaults to local/Ollama -- nothing breaks.
"""

import os

# "local" (Ollama) or "gemini" (Gemini API)
LLM_BACKEND = os.environ.get("LLM_BACKEND", "local").lower()

# --- Local (Ollama) settings ---
OLLAMA_MODEL = "llama3.1"

# --- Gemini API settings ---
# NOTE: Google retires Gemini model versions on a rolling basis (a few times
# a year). If either of these ever 404s again, check the current list at
# https://ai.google.dev/gemini-api/docs/models and swap the name below --
# nothing else in the code needs to change.
GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY", "")
GEMINI_MODEL = "gemini-flash-latest"  # auto-updating alias to Google's current flash model
GEMINI_EMBED_MODEL = "models/gemini-embedding-001"  # replacement for retired text-embedding-004

# --- Shared storage settings ---
# IMPORTANT: local (MiniLM) and Gemini embeddings are different vector spaces --
# they can't be mixed in one collection. Keeping them in separate collections
# means switching LLM_BACKEND never silently corrupts your existing data;
# it just starts (or reuses) a separate library for that backend.
DB_FOLDER = "chroma_db"
COLLECTION_NAME = f"policy_docs_{LLM_BACKEND}"


def describe():
    """Human-readable summary, useful for startup logs / debugging."""
    if LLM_BACKEND == "gemini":
        key_status = "SET" if GEMINI_API_KEY else "MISSING (required for Gemini mode!)"
        return f"Backend: Gemini API ({GEMINI_MODEL}) | API key: {key_status}"
    return f"Backend: Local Ollama ({OLLAMA_MODEL})"