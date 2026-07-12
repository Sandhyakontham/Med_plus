"""
agent.py
The actual "agent": takes a user question, retrieves the most relevant
chunks from ChromaDB, builds the grounded prompt, and calls whichever
LLM backend is set in config.py (local Ollama, or Gemini API).

Setup:
    Local mode (default):
        1. Install Ollama: https://ollama.com/download
        2. Pull a model (one time):  ollama pull llama3.1
    Gemini mode:
        1. Get a free API key: https://aistudio.google.com/apikey
        2. export LLM_BACKEND=gemini
           export GEMINI_API_KEY=your_key_here

    Then run ingest.py first (only needs to be done once per backend,
    or whenever docs change).

Run:
    python agent.py
"""

import re

import chromadb

import config
import llm_backend
from prompts import SYSTEM_PROMPT, NOT_FOUND_PHRASES

TOP_K = 3  # how many chunks to retrieve per question


def get_collection():
    embedder = llm_backend.get_embedder()
    client = chromadb.PersistentClient(path=config.DB_FOLDER)
    return client.get_or_create_collection(
        name=config.COLLECTION_NAME, embedding_function=embedder
    )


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
    return f"""CONTEXT:
{context_block}

QUESTION:
{question}
"""


def clean_answer(answer, chunks):
    """
    Code-side safety net, two layers:

    1. If the answer says the info wasn't found, strip any citation tag
       entirely (models sometimes attach a citation out of habit even
       when they just said they don't know).
    2. VALIDATE every citation against the sources actually retrieved.
       If the model cites a document/page that was never given to it
       (a fabricated source), strip that citation and flag it. This
       catches hallucinated sources, which are worse than no citation.
    """
    if any(phrase in answer.lower() for phrase in NOT_FOUND_PHRASES):
        answer = re.sub(r'\[Source:.*?\]', '', answer).strip()
        answer = re.sub(r'\s{2,}', ' ', answer)
        return answer

    # Build the set of (source, page) pairs that were ACTUALLY retrieved
    valid_sources = {(c["source"], str(c["page"])) for c in chunks}

    fabricated_found = False

    def check_citation(match):
        nonlocal fabricated_found
        cited_source = match.group(1).strip()
        cited_page = match.group(2).strip()
        if (cited_source, cited_page) not in valid_sources:
            fabricated_found = True
            return ""  # remove the fabricated citation
        return match.group(0)  # keep valid citations as-is

    citation_pattern = r'\[Source:\s*([^,]+),\s*Page\s*([^\]]+)\]'
    answer = re.sub(citation_pattern, check_citation, answer)
    answer = re.sub(r'\s{2,}', ' ', answer).strip()

    if fabricated_found:
        answer += ("\n\n[Note: The model referenced a source that wasn't in "
                    "the retrieved documents. That citation has been removed. "
                    "Treat this answer with extra caution and verify manually.]")

    return answer


def ask_agent(collection, question):
    chunks = retrieve_chunks(collection, question)
    if not chunks:
        return "No relevant documents found. Have you run ingest.py?"

    user_prompt = build_prompt(question, chunks)
    raw_answer = llm_backend.chat(SYSTEM_PROMPT, user_prompt)
    return clean_answer(raw_answer, chunks)


def main():
    print(config.describe())
    collection = get_collection()

    print("Med-Context AI agent ready.")
    print("Type a question (or 'quit' to exit).\n")
    while True:
        question = input("Q: ").strip()
        if question.lower() in ("quit", "exit"):
            break
        try:
            answer = ask_agent(collection, question)
        except Exception as e:
            print(f"\nError talking to the model: {e}")
            if config.LLM_BACKEND == "gemini":
                print("Check GEMINI_API_KEY is set and valid.\n")
            else:
                print("Is Ollama running? Try 'ollama serve' in another terminal, "
                      "and make sure you've run 'ollama pull llama3.1'.\n")
            continue
        print(f"\nA: {answer}\n")


if __name__ == "__main__":
    main()
