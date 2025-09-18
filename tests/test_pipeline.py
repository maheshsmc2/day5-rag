import numpy as np
from ingest import chunk_text
from embed import EmbeddingBackend
from index import build_faiss_index
from retriever import topk

def test_chunk_basic():
    s = "Hello world. How are you? I am fine."
    chunks = chunk_text(s, target_tokens=5, overlap=2)
    assert len(chunks) >= 1
    assert all(isinstance(c, str) and c for c in chunks)

def test_embed_deterministic():
    texts = ["a", "b", "a"]
    X = EmbeddingBackend("mock", dim=16).encode(texts)
    assert X.shape == (3, 16)
    assert np.allclose(np.linalg.norm(X, axis=1), 1, atol=1e-4)
    assert np.allclose(X[0], X[2])

def test_index_and_query():
    docs = ["alpha beta", "refund approved in 7 days", "support hours 9am-6pm JST"]
    X = EmbeddingBackend("mock", dim=32).encode(docs)
    idx = build_faiss_index(X)
    q = EmbeddingBackend("mock", dim=32).encode(["refund policy"])[0]
    D, I = topk(q, idx, k=2)
    assert len(I) == 2
