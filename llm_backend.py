"""
llm_backend.py
The only file that knows the difference between "local" and "gemini" mode.
Everything else (agent.py, streamlit_app.py) just calls get_embedder() and
chat() and doesn't care which backend is actually running underneath.
"""

import config


def get_embedder():
    """Returns a Chroma-compatible embedding function for the active backend."""
    if config.LLM_BACKEND == "gemini":
        return GeminiEmbeddingFunction()
    from chromadb.utils import embedding_functions
    return embedding_functions.SentenceTransformerEmbeddingFunction(
        model_name="all-MiniLM-L6-v2"
    )


def chat(system_prompt, user_prompt):
    """Sends a system + user prompt to the active backend, returns the text reply."""
    if config.LLM_BACKEND == "gemini":
        return _gemini_chat(system_prompt, user_prompt)
    return _ollama_chat(system_prompt, user_prompt)


# ---------- Gemini backend ----------

class GeminiEmbeddingFunction:
    """
    Newer ChromaDB versions (1.x) formally register embedding functions and
    require name() / get_config() / build_from_config() in addition to
    __call__ -- a plain callable used to be enough, it no longer is.
    """

    def __init__(self, api_key=None, model=None):
        self._api_key = api_key or config.GEMINI_API_KEY
        self._model = model or config.GEMINI_EMBED_MODEL

    def __call__(self, input):
        import google.generativeai as genai
        genai.configure(api_key=self._api_key)
        result = genai.embed_content(
            model=self._model,
            content=input,
            task_type="retrieval_document",
        )
        embeddings = result["embedding"]
        if embeddings and isinstance(embeddings[0], float):
            embeddings = [embeddings]
        return embeddings

    def embed_query(self, input):
        """
        ChromaDB calls this (not __call__) when embedding a search query,
        as opposed to when storing documents.
        """
        import google.generativeai as genai
        genai.configure(api_key=self._api_key)
        result = genai.embed_content(
            model=self._model,
            content=input,
            task_type="retrieval_query",
        )
        embeddings = result["embedding"]
        if embeddings and isinstance(embeddings[0], float):
            embeddings = [embeddings]
        return embeddings

    @staticmethod
    def name():
        return "gemini_text_embedding_004"

    def get_config(self):
        return {"api_key": self._api_key, "model": self._model}

    @staticmethod
    def build_from_config(config_dict):
        return GeminiEmbeddingFunction(api_key=config_dict.get("api_key"),
            model=config_dict.get("model"),
        )


def _gemini_chat(system_prompt, user_prompt):
    import google.generativeai as genai

    if not config.GEMINI_API_KEY:
        raise RuntimeError(
            "GEMINI_API_KEY is not set. Get a free key from "
            "https://aistudio.google.com/apikey and set it as an env var."
        )

    genai.configure(api_key=config.GEMINI_API_KEY)
    model = genai.GenerativeModel(
        model_name=config.GEMINI_MODEL,
        system_instruction=system_prompt,
    )
    response = model.generate_content(user_prompt)
    return response.text


# ---------- Local (Ollama) backend ----------

def _ollama_chat(system_prompt, user_prompt):
    import ollama
    response = ollama.chat(
        model=config.OLLAMA_MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    )
    return response["message"]["content"]
