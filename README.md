# RAG-Mini (Day-5 Code Revision)

Minimal ingest → embed → index → retrieve pipeline for revision and testing.

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate
python -m pip install -U pip wheel setuptools
pip install -r requirements.txt

python ingest.py --input sample --out data/chunks.txt
python embed.py  --in data/chunks.txt --out data/vecs.npy
python index.py  --vec data/vecs.npy --out store.faiss
python app.py --query "refund policy" --k 3 --index store.faiss
```

## Notes
- Embeddings default to a deterministic **mock** backend for offline tests.
- Replace with a real model in `embed.py` (`local` branch) when ready.
