"""
retriever.py — FAISS index construction and semantic search with relevance re-ranking.
"""

import numpy as np
import faiss
from openai import OpenAI
from dotenv import load_dotenv
import os

load_dotenv(override=True)

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

EMBEDDING_MODEL = "text-embedding-3-small"
TOP_K = 3   # number of chunks to return per query


def build_index(embeddings: list[list[float]]) -> faiss.IndexFlatIP:
    """
    Build a FAISS inner-product index from pre-computed embeddings.

    IndexFlatIP performs exact (brute-force) cosine similarity search when the
    vectors are L2-normalised, which we do here.  For a document store that fits
    in RAM this is fast enough; swap to IndexIVFFlat for millions of chunks.

    Args:
        embeddings: List of equal-length float vectors (one per chunk).

    Returns:
        A trained FAISS index ready for search.
    """
    vectors = np.array(embeddings, dtype=np.float32)
    # L2-normalise so inner product == cosine similarity
    faiss.normalize_L2(vectors)
    dim = vectors.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(vectors)
    return index


def embed_query(query: str) -> np.ndarray:
    """
    Embed a user query with the same model used for chunks.

    Args:
        query: Natural-language question string.

    Returns:
        1-D numpy float32 array of length 1536, L2-normalised.

    Raises:
        openai.OpenAIError: On API failure.
    """
    response = client.embeddings.create(
        model=EMBEDDING_MODEL,
        input=[query],
    )
    vector = np.array(response.data[0].embedding, dtype=np.float32).reshape(1, -1)
    faiss.normalize_L2(vector)
    return vector


def search(index: faiss.IndexFlatIP, chunks: list[str], query: str, top_k: int = TOP_K) -> list[dict]:
    """
    Run semantic search and return the top-k chunks re-ranked by score.

    Steps:
      1. Embed the query.
      2. Search the FAISS index for the nearest *top_k* vectors.
      3. Package results with their similarity scores.
      4. Re-rank in descending score order (FAISS already returns them sorted,
         but explicit re-ranking makes the contract clear and survives index swaps).

    Args:
        index: FAISS index built by :func:`build_index`.
        chunks: Original text chunks in the same order they were indexed.
        query: User's question.
        top_k: How many chunks to retrieve.

    Returns:
        List of dicts with keys ``text`` (str) and ``score`` (float, 0-1),
        sorted from most to least relevant.
    """
    query_vector = embed_query(query)
    scores, indices = index.search(query_vector, top_k)

    results = []
    for score, idx in zip(scores[0], indices[0]):
        if idx == -1:
            # FAISS returns -1 when fewer chunks exist than top_k
            continue
        results.append({"text": chunks[idx], "score": float(score)})

    # Re-rank by descending cosine similarity score
    results.sort(key=lambda r: r["score"], reverse=True)
    return results
