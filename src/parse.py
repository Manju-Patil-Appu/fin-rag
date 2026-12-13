import json
import re
from pathlib import Path

from bs4 import BeautifulSoup

RAW_DIR = Path("data/raw")
OUT_DIR = Path("data/processed")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Matches headings like "Item 1A." / "ITEM 7 -" at the start of a line
ITEM_RE = re.compile(r"^\s*item\s+(\d{1,2}[A-C]?)\s*[\.\:\-–—]?\s*(.*)$", re.IGNORECASE)


def html_to_lines(html: str) -> list[str]:
    """Strip HTML down to a list of clean text lines."""
    soup = BeautifulSoup(html, "lxml")
    for tag in soup(["script", "style", "head"]):
        tag.decompose()
    # hidden XBRL header block (ix:header) is pure junk
    for tag in soup.find_all(["ix:header"]):
        tag.decompose()

    text = soup.get_text("\n")
    text = text.replace("\xa0", " ")
    lines = [re.sub(r"\s+", " ", ln).strip() for ln in text.split("\n")]
    return [ln for ln in lines if ln]


def split_sections(lines: list[str]) -> list[dict]:
    """Find 'Item X' headings and cut the document between them."""
    marks = []  # (line_index, item_id, title)
    for i, ln in enumerate(lines):
        m = ITEM_RE.match(ln)
        if m and len(ln) < 120:  # headings are short; body sentences are long
            marks.append((i, m.group(1).upper(), m.group(2).strip()))

    # section i runs from its heading to the next heading
    candidates = []
    for k, (idx, item, title) in enumerate(marks):
        end = marks[k + 1][0] if k + 1 < len(marks) else len(lines)
        candidates.append({"item": item, "title": title,
                           "text": "\n".join(lines[idx + 1:end])})

    # table-of-contents trap: keep the longest candidate per item
    best = {}
    for c in candidates:
        if c["item"] not in best or len(c["text"]) > len(best[c["item"]]["text"]):
            best[c["item"]] = c
    return sorted(best.values(), key=lambda c: len(c["text"]), reverse=True)


def parse_file(path: Path) -> dict:
    ticker, date = path.stem.split("_")
    html = path.read_text(encoding="utf-8", errors="ignore")
    sections = split_sections(html_to_lines(html))
    return {"ticker": ticker, "date": date, "sections": sections}


if __name__ == "__main__":
    for path in sorted(RAW_DIR.glob("*.html")):
        doc = parse_file(path)
        out = OUT_DIR / f"{path.stem}.json"
        out.write_text(json.dumps(doc, indent=2), encoding="utf-8")
        sizes = {s["item"]: len(s["text"]) // 1000 for s in doc["sections"][:5]}
        print(f"{path.name:28} {len(doc['sections']):2} sections | biggest (KB chars): {sizes}")
        