from typing import Tuple
import numpy as np, faiss

def topk(query_vec: np.ndarray, index: faiss.Index, k: int = 3) -> Tuple[np.ndarray, np.ndarray]:
    assert query_vec.ndim == 1, "query must be shape (d,)"
    q = query_vec.reshape(1, -1).astype(np.float32)
    D, I = index.search(q, k)
    return D[0], I[0]
