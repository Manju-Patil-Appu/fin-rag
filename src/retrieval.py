import json
import re
from pathlib import Path

import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

CHUNK_DIR = Path("data/chunks")
INDEX_DIR = Path("data/index")
INDEX_DIR.mkdir(parents=True, exist_ok=True)

MODEL_NAME = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def load_chunks(strategy: str) -> list[dict]:
    path = CHUNK_DIR / f"{strategy}.jsonl"
    return [json.loads(l) for l in path.open(encoding="utf-8")]


def tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9$%.,]+", text.lower())


class Retriever:
    def __init__(self, strategy: str = "section"):
        self.strategy = strategy
        self.chunks = load_chunks(strategy)
        self.model = SentenceTransformer(MODEL_NAME)

        # dense index (cached on disk so we embed only once)
        emb_path = INDEX_DIR / f"{strategy}_emb.npy"
        if emb_path.exists():
            emb = np.load(emb_path)
        else:
            texts = [c["text"] for c in self.chunks]
            emb = self.model.encode(texts, batch_size=32, normalize_embeddings=True,
                                    show_progress_bar=True)
            np.save(emb_path, emb)
        self.index = faiss.IndexFlatIP(emb.shape[1])
        self.index.add(emb.astype("float32"))

        # keyword index
        self.bm25 = BM25Okapi([tokenize(c["text"]) for c in self.chunks])

    def dense(self, query: str, k: int = 5) -> list[tuple[int, float]]:
        q = self.model.encode([QUERY_PREFIX + query], normalize_embeddings=True)
        scores, ids = self.index.search(q.astype("float32"), k)
        return list(zip(ids[0].tolist(), scores[0].tolist()))

    def keyword(self, query: str, k: int = 5) -> list[tuple[int, float]]:
        scores = self.bm25.get_scores(tokenize(query))
        top = np.argsort(scores)[::-1][:k]
        return [(int(i), float(scores[i])) for i in top]

    def show(self, results: list[tuple[int, float]]) -> None:
        for i, score in results:
            c = self.chunks[i]
            preview = c["text"].replace("\n", " ")[:150]
            print(f"  {score:6.3f} | {c['id']}\n         {preview}")


if __name__ == "__main__":
    r = Retriever("section")
    questions = [
        "What was Apple's total net sales in fiscal 2025?",
        "What are Microsoft's main cybersecurity risks?",
        "How much did Amazon spend on capital expenditures?",
    ]
    for q in questions:
        print(f"\nQ: {q}")
        print(" DENSE (embeddings):")
        r.show(r.dense(q))
        print(" KEYWORD (BM25):")
        r.show(r.keyword(q))