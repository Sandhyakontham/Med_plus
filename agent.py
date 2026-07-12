"""
agent.py
The actual "agent": takes a user question, retrieves the most relevant
chunks from ChromaDB, builds the grounded prompt, and calls a LOCAL model
via Ollama -- no API key, no internet dependency, no cost.

Setup:
    1. Install Ollama: https://ollama.com/download
    2. Pull a model (one time):  ollama pull llama3.1
    3. Run ingest.py first (only needs to be done once, or when docs change)

Run:
    python agent.py
"""

import re
import chromadb
from chromadb.utils import embedding_functions
import ollama

DB_FOLDER = "chroma_db"
COLLECTION_NAME = "policy_docs"
TOP_K = 3  # how many chunks to retrieve per question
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


def get_collection():
    embedder = embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2"
    )
    client = chromadb.PersistentClient(path=DB_FOLDER)
    return client.get_or_create_collection(name=COLLECTION_NAME, embedding_function=embedder)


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
    not_found_phrases = [
        "not mentioned", "unable to determine", "cannot provide",
        "not covered in", "no information", "not found in the context",
        "does not mention", "isn't mentioned", "is not specified",
        "cannot confirm", "not specified", "no coverage",
    ]
    if any(phrase in answer.lower() for phrase in not_found_phrases):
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
    response = ollama.chat(
        model=OLLAMA_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
    )
    return clean_answer(response["message"]["content"], chunks)


def main():
    collection = get_collection()

    print("Med-Context AI agent ready (running locally via Ollama).")
    print("Type a question (or 'quit' to exit).\n")
    while True:
        question = input("Q: ").strip()
        if question.lower() in ("quit", "exit"):
            break
        try:
            answer = ask_agent(collection, question)
        except Exception as e:
            print(f"\nError talking to Ollama: {e}")
            print("Is Ollama running? Try 'ollama serve' in another terminal, "
                  "and make sure you've run 'ollama pull llama3.1'.\n")
            continue
        print(f"\nA: {answer}\n")


if __name__ == "__main__":
    main()