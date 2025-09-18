import argparse, os
from typing import List, Literal
import numpy as np

class EmbeddingBackend:
    def __init__(self, kind: Literal["mock"], dim: int = 128):
        self.kind, self.dim = kind, dim

    def encode(self, texts: List[str]) -> np.ndarray:
        if self.kind == "mock":
            vecs = []
            for t in texts:
                s = abs(hash(t)) % (2**32)
                r = np.random.default_rng(s)
                vecs.append(r.standard_normal(self.dim).astype(np.float32))
            X = np.stack(vecs) if vecs else np.zeros((0, self.dim), dtype=np.float32)
            norms = np.linalg.norm(X, axis=1, keepdims=True) + 1e-12
            X = X / norms
            return X
        raise ValueError("unknown backend")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--dim", type=int, default=128)
    args = ap.parse_args()
    with open(args.inp, "r", encoding="utf-8") as f:
        chunks = [line.strip() for line in f if line.strip()]
    X = EmbeddingBackend("mock", dim=args.dim).encode(chunks)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    np.save(args.out, X)
    print(f"embedded {len(chunks)} chunks → {args.out} shape={X.shape}")

if __name__ == "__main__":
    main()
