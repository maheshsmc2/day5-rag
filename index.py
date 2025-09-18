import argparse, os
import numpy as np, faiss

def build_faiss_index(X: np.ndarray) -> faiss.Index:
    assert X.ndim == 2 and X.dtype == np.float32, "X must be (N,d) float32"
    _, d = X.shape
    index = faiss.IndexFlatL2(d)
    if len(X):
        index.add(X)
    return index

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vec", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    X = np.load(args.vec).astype(np.float32)
    index = build_faiss_index(X)
    faiss.write_index(index, args.out)
    print(f"index ntotal={index.ntotal} → {args.out}")

if __name__ == "__main__":
    main()
