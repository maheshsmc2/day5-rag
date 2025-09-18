import argparse, os, re
from typing import List

def _words(s: str):
    return s.strip().split()

def chunk_text(raw: str, target_tokens: int = 60, overlap: int = 10) -> List[str]:
    assert target_tokens > overlap >= 0, "invalid chunk params"
    text = re.sub(r"\s+", " ", raw.strip())
    sents = re.split(r"(?<=[.!?])\s+", text)
    chunks, buf = [], []
    buf_len = 0
    for s in sents:
        wl = len(_words(s))
        if wl > target_tokens:
            words = _words(s)
            step = max(1, target_tokens - overlap)
            for i in range(0, len(words), step):
                window = words[i:i+step]
                chunks.append(" ".join(window))
            tail = words[-overlap:] if overlap else []
            buf = [" ".join(tail)] if tail else []
            buf_len = len(_words(" ".join(buf))) if buf else 0
            continue
        if buf_len + wl <= target_tokens:
            buf.append(s)
            buf_len += wl
        else:
            chunks.append(" ".join(buf))
            tail = _words(chunks[-1])[-overlap:] if overlap else []
            buf = [" ".join(tail), s] if tail else [s]
            buf_len = len(_words(" ".join(buf)))
    if buf:
        chunks.append(" ".join(buf))
    return [c.strip() for c in chunks if c.strip()]

def load_dir(path: str) -> str:
    texts = []
    for fn in sorted(os.listdir(path)):
        p = os.path.join(path, fn)
        if os.path.isfile(p):
            with open(p, "r", encoding="utf-8") as f:
                texts.append(f.read())
    return "\n\n".join(texts)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--target_tokens", type=int, default=60)
    ap.add_argument("--overlap", type=int, default=10)
    args = ap.parse_args()

    raw = load_dir(args.input)
    chunks = chunk_text(raw, args.target_tokens, args.overlap)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for c in chunks:
            f.write(c + "\n")
    print(f"wrote {len(chunks)} chunks to {args.out}")

if __name__ == "__main__":
    main()
