import argparse, numpy as np, faiss
from embed import EmbeddingBackend
from index import build_faiss_index
from retriever import topk

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", default="store.faiss")
    ap.add_argument("--query", required=True)
    ap.add_argument("--k", type=int, default=3)
    args = ap.parse_args()

    try:
        index = faiss.read_index(args.index)
    except Exception:
        print("No index found; building a tiny in-memory one from sample vectors.")
        # Minimal demo index
        docs = ["alpha beta", "refund approved in 7 days", "support hours 9am-6pm JST"]
        X = EmbeddingBackend("mock", dim=128).encode(docs)
        index = build_faiss_index(X)

    qv = EmbeddingBackend("mock", dim=128).encode([args.query])[0]
    D, I = topk(qv, index, k=args.k)
    print({"neighbors": I.tolist(), "distances": np.round(D, 3).tolist()})

if __name__ == "__main__":
    main()
