from sentence_transformers import SentenceTransformer
import os
from typing import Optional

# Lazy-load the LLM to avoid heavy initialization at import time.
_llm = None
_llm_model_path = os.path.join(os.path.dirname(__file__), "..", "models", "tinyllama-1.1b-chat-v1.0.Q5_K_M.gguf")

# Lazy-load the embedding model as well
_embed_model = None

def get_embed_model():
    global _embed_model
    if _embed_model is None:
        try:
            _embed_model = SentenceTransformer('all-MiniLM-L6-v2')
        except Exception as e:
            print(f"Failed to load embedding model: {e}")
            raise
    return _embed_model

def _get_llm():
    global _llm
    if _llm is None:
        try:
            from llama_cpp import Llama
            _llm = Llama(model_path=_llm_model_path, n_ctx=2048)
        except Exception as e:
            print(f"Failed to load LLM: {e}")
            raise
    return _llm


def get_answer(question: str, context: str):
    llm = _get_llm()
    prompt = f"""<|system|>
You are a helpful assistant that ONLY answers questions using the provided context. You MUST NOT use any knowledge outside the context. If the question cannot be answered from the context provided, you MUST respond with: "I don't know"

Context Information:
{context}

Instructions:
1. Answer ONLY from the context above
2. If the context does not contain information to answer the question, respond with "I don't know"
3. Do NOT use any external knowledge
4. Do NOT make up information

<|user|>
Question: {question}

Answer based ONLY on the context above:
<|assistant|>"""

    response = llm(prompt, max_tokens=256, stop=["<|user|>", "\n\n"])
    # llama_cpp returns dict-like; ensure compatibility
    try:
        return response["choices"][0]["text"]
    except Exception:
        return str(response)