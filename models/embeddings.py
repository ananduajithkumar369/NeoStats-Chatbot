# models/embeddings.py
import os
import hashlib
import numpy as np
import openai
from config import config as cfg

# If OPENAI_API_KEY is set and non-empty, we try OpenAI embeddings.
USE_OPENAI = bool(cfg.OPENAI_API_KEY and cfg.OPENAI_API_KEY.strip())

openai.api_key = cfg.OPENAI_API_KEY if USE_OPENAI else None

def _hash_embed(text, dim=1536):
    """
    Deterministic pseudo-embedding for local testing:
    Hash the text and create a float vector of length dim.
    """
    h = hashlib.sha256(text.encode("utf-8")).digest()
    # expand digest into floats deterministically
    out = np.zeros(dim, dtype=np.float32)
    # repeat digest to fill vector
    for i in range(dim):
        out[i] = h[i % len(h)] / 255.0
    # normalize
    out = out / (np.linalg.norm(out) + 1e-10)
    return out.tolist()

def embed_texts(texts):
    if USE_OPENAI:
        try:
            resp = openai.embeddings.create(model=cfg.EMBEDDING_MODEL, input=texts)
            return [item.embedding for item in resp.data]
        except Exception as e:
            # fallback to hashed embeddings if OpenAI fails (quota / network)
            print("[embed_texts] OpenAI failed, falling back to local hash embeddings:", e)
            return [_hash_embed(t) for t in texts]
    else:
        # local deterministic embeddings for dev/test
        return [_hash_embed(t) for t in texts]