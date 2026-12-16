"""embeddings.py - Create embeddings and build / save / load a FAISS index."""

import os
import pickle

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

MODEL_NAME = "all-MiniLM-L6-v2"
INDEX_FOLDER = "index_store"

_model = None  # loaded once and reused (loading is slow)


def get_model():
    """Load the embedding model the first time and reuse it afterwards."""
    global _model
    if _model is None:
        _model = SentenceTransformer(MODEL_NAME)
    return _model


def embed_texts(texts):
    """Convert a list of strings into a float32 numpy array of vectors.

    Vectors are normalized, so inner product = cosine similarity.
    """
    model = get_model()
    vectors = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    return np.array(vectors, dtype="float32")


def build_index(chunks):
    """Embed all chunks and store them in a FAISS index. Returns the index."""
    if not chunks:
        raise ValueError("There are no chunks to index.")
    vectors = embed_texts([c["text"] for c in chunks])
    index = faiss.IndexFlatIP(vectors.shape[1])  # exact search, cosine similarity
    index.add(vectors)
    return index


def save_index(index, chunks, folder=INDEX_FOLDER):
    """Save the FAISS index and its chunks to disk."""
    os.makedirs(folder, exist_ok=True)
    faiss.write_index(index, os.path.join(folder, "index.faiss"))
    with open(os.path.join(folder, "chunks.pkl"), "wb") as f:
        pickle.dump(chunks, f)


def load_index(folder=INDEX_FOLDER):
    """Load a saved index and chunks from disk. Returns (index, chunks)."""
    index = faiss.read_index(os.path.join(folder, "index.faiss"))
    with open(os.path.join(folder, "chunks.pkl"), "rb") as f:
        chunks = pickle.load(f)
    return index, chunks