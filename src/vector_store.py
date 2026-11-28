
import faiss
import numpy as np


def create_vector_store(embeddings):
    """
    Store embeddings in a FAISS index.
    """

    embeddings = np.asarray(
        embeddings,
        dtype="float32"
    )

    # Normalize vectors for cosine similarity
    faiss.normalize_L2(embeddings)

    # Create a similarity-search index
    dimension = embeddings.shape[1]

    index = faiss.IndexFlatIP(dimension)

    # Store embeddings
    index.add(embeddings)

    return index


def search_similar_chunks(
    index,
    query_embedding,
    chunks,
    top_k=3
):
    """
    Retrieve the most relevant chunks.
    """

    query_embedding = np.asarray(
        query_embedding,
        dtype="float32"
    ).reshape(1, -1)

    # Normalize query vector
    faiss.normalize_L2(query_embedding)

    # Search the index
    scores, indices = index.search(
        query_embedding,
        min(top_k, index.ntotal)
    )

    results = []

    for score, idx in zip(scores[0], indices[0]):

        if idx == -1:
            continue

        results.append({
            "chunk": chunks[idx],
            "score": float(score)
        })

    return results
