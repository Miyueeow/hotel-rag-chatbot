"""
retriever.py
------------
Handles the "R" in RAG: given a user question, find the most relevant
knowledge base entries using LOCAL, FREE embeddings (no API cost at all,
runs on your own machine via sentence-transformers).

This keeps your retrieval step completely free and unlimited, separate
from the LLM generation step (which uses ask_llm() / Groq).
"""

import json
import numpy as np
from sentence_transformers import SentenceTransformer

# Small, fast, free local embedding model (~80MB, downloads once)
_MODEL_NAME = "all-MiniLM-L6-v2"

_model = None
_kb_entries = None
_kb_embeddings = None


def _load_model():
    global _model
    if _model is None:
        _model = SentenceTransformer(_MODEL_NAME)
    return _model


def load_knowledge_base(path: str = "knowledge_base.json"):
    """
    Loads the knowledge base and pre-computes embeddings for every entry.
    Call this once at startup.
    """
    global _kb_entries, _kb_embeddings

    with open(path, "r", encoding="utf-8") as f:
        _kb_entries = json.load(f)

    model = _load_model()
    texts = [entry["content"] for entry in _kb_entries]
    _kb_embeddings = model.encode(texts, convert_to_numpy=True, normalize_embeddings=True)

    print(f"Loaded {len(_kb_entries)} knowledge base entries and computed embeddings.")


def _cosine_similarity(a, b):
    # Both a and b are already normalized, so dot product = cosine similarity
    return np.dot(b, a)


def retrieve(query: str, top_k: int = 3, min_score: float = 0.3):
    """
    Returns the top_k most relevant knowledge base entries for a given query.
    Entries below min_score are filtered out (helps avoid irrelevant context
    when the question isn't covered by the knowledge base at all).
    """
    if _kb_entries is None or _kb_embeddings is None:
        raise RuntimeError("Knowledge base not loaded. Call load_knowledge_base() first.")

    model = _load_model()
    query_embedding = model.encode(query, convert_to_numpy=True, normalize_embeddings=True)

    scores = _cosine_similarity(query_embedding, _kb_embeddings)
    ranked_indices = np.argsort(scores)[::-1][:top_k]

    results = []
    for idx in ranked_indices:
        score = float(scores[idx])
        if score >= min_score:
            results.append({
                "id": _kb_entries[idx]["id"],
                "content": _kb_entries[idx]["content"],
                "score": round(score, 3),
            })

    return results


if __name__ == "__main__":
    # Quick manual test
    load_knowledge_base()
    test_query = "How long do I have to return something?"
    matches = retrieve(test_query)
    print(f"\nQuery: {test_query}")
    for m in matches:
        print(f"  [{m['score']}] {m['id']}: {m['content']}")
