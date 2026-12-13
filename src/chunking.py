import json
import string
from pathlib import Path

PROC_DIR = Path("data/processed")
OUT_DIR = Path("data/chunks")
OUT_DIR.mkdir(parents=True, exist_ok=True)

MIN_SECTION_CHARS = 300  # skip near-empty sections (e.g. "Item 4: Not applicable")


def make_header(doc: dict, sec: dict) -> str:
    title = string.capwords(sec["title"]) if sec["title"] else ""
    return f"{doc['ticker']} FY{doc['date'][:4]} 10-K | Item {sec['item']} {title}".strip()


def fixed_chunks(text: str, size: int = 250, overlap: int = 50) -> list[str]:
    """Sliding window over words, ignoring line boundaries."""
    words = text.split()
    step = size - overlap
    chunks = []
    for start in range(0, len(words), step):
        piece = words[start:start + size]
        if chunks and len(piece) < 40:  # drop a tiny leftover tail
            break
        chunks.append(" ".join(piece))
        if start + size >= len(words):
            break
    return chunks


def section_chunks(text: str, max_words: int = 220) -> list[str]:
    """Pack whole lines together up to max_words; split only oversized lines."""
    chunks, current, count = [], [], 0
    for line in text.split("\n"):
        n = len(line.split())
        if n > max_words:  # a giant line: fall back to the sliding window
            if current:
                chunks.append("\n".join(current))
                current, count = [], 0
            chunks.extend(fixed_chunks(line, size=max_words, overlap=40))
            continue
        if count + n > max_words and current:
            chunks.append("\n".join(current))
            current, count = [], 0
        current.append(line)
        count += n
    if current:
        chunks.append("\n".join(current))
    return chunks


def build(strategy: str) -> list[dict]:
    out = []
    for path in sorted(PROC_DIR.glob("*.json")):
        doc = json.loads(path.read_text(encoding="utf-8"))
        for sec in doc["sections"]:
            if len(sec["text"]) < MIN_SECTION_CHARS:
                continue
            if strategy == "fixed":
                pieces = fixed_chunks(sec["text"])
                header = ""
            else:
                pieces = section_chunks(sec["text"])
                header = make_header(doc, sec) + "\n"
            for n, piece in enumerate(pieces):
                out.append({
                    "id": f"{doc['ticker']}_{doc['date']}_{sec['item']}_{strategy}_{n}",
                    "ticker": doc["ticker"],
                    "date": doc["date"],
                    "item": sec["item"],
                    "strategy": strategy,
                    "text": header + piece,
                    "n_words": len((header + piece).split()),
                })
    return out


if __name__ == "__main__":
    for strategy in ("fixed", "section"):
        chunks = build(strategy)
        out = OUT_DIR / f"{strategy}.jsonl"
        with out.open("w", encoding="utf-8") as f:
            for c in chunks:
                f.write(json.dumps(c) + "\n")
        words = [c["n_words"] for c in chunks]
        print(f"{strategy:8} {len(chunks):6} chunks | avg {sum(words)/len(words):.0f} words "
              f"| min {min(words)} | max {max(words)}")