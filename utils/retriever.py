import numpy as np
from models.embeddings import embed_texts

INDEX_FILE = "vector_index.npy"
TEXTS_FILE = "vector_texts.npy"

def cosine_similarity(a, b):
    a = np.array(a)
    b = np.array(b)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-10))

def retrieve(query, top_k=3):
    # Load stored embeddings and texts
    embeddings = np.load(INDEX_FILE, allow_pickle=True)
    docs = np.load(TEXTS_FILE, allow_pickle=True)

    # Embed query
    q_emb = embed_texts([query])[0]

    # Calculate similarities
    scores = [cosine_similarity(q_emb, emb) for emb in embeddings]

    # Sort top K
    top_ids = np.argsort(scores)[::-1][:top_k]

    results = []
    for i in top_ids:
        results.append({
            "document": {
                "text": docs[i],
                "source": f"document_{i+1}"
            },
            "score": float(scores[i])
        })

    return results
