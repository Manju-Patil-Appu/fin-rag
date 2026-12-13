import json
import re
import warnings
from pathlib import Path

from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)

RAW_DIR = Path("data/raw")
OUT_DIR = Path("data/processed")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# Matches headings like "Item 1A." / "ITEM 7 -" at the start of a line
ITEM_RE = re.compile(r"^\s*item\s+(\d{1,2}[A-C]?)\s*[\.\:\-–—]?\s*(.*)$", re.IGNORECASE)

BLOCK_TAGS = ["div", "p", "tr", "li", "h1", "h2", "h3", "h4", "h5", "h6", "table"]


def html_to_lines(html: str) -> list[str]:
    """Strip HTML down to clean text lines, breaking only at block boundaries."""
    soup = BeautifulSoup(html, "lxml")
    for tag in soup(["script", "style", "head"]):
        tag.decompose()
    for tag in soup.find_all(["ix:header"]):
        tag.decompose()

    for br in soup.find_all("br"):
        br.replace_with("\n")
    for cell in soup.find_all(["td", "th"]):
        cell.append(" ")          # keep table cells separated by a space
    for tag in soup.find_all(BLOCK_TAGS):
        tag.append("\n")          # newline only at block boundaries

    text = soup.get_text("")      # inline tags are joined with nothing
    text = text.replace("\xa0", " ")
    lines = [re.sub(r"\s+", " ", ln).strip() for ln in text.split("\n")]
    return [ln for ln in lines if ln]


def split_sections(lines: list[str]) -> list[dict]:
    """Find 'Item X' headings, merge repeated headings, keep the real section."""
    marks = []  # (line_index, item_id, title)
    for i, ln in enumerate(lines):
                m = ITEM_RE.match(ln)
                # headings may be long, but cross-references like "Item 1A of Part I..."
                # continue with a lowercase word, while real titles start uppercase
                if m and len(ln) < 250 and not m.group(2).strip()[:1].islower():
                    marks.append((i, m.group(1).upper(), m.group(2).strip()))
            # consecutive marks of the same item belong to one section (running page headers)
    runs = []
    for k, (idx, item, title) in enumerate(marks):
        end = marks[k + 1][0] if k + 1 < len(marks) else len(lines)
        body = "\n".join(lines[idx + 1:end])
        if runs and runs[-1]["item"] == item:
            runs[-1]["text"] += "\n" + body
            if not runs[-1]["title"]:
                runs[-1]["title"] = title
        else:
            runs.append({"item": item, "title": title, "text": body})

    # table-of-contents trap: keep the longest run per item
    best = {}
    for r in runs:
        if r["item"] not in best or len(r["text"]) > len(best[r["item"]]["text"]):
            best[r["item"]] = r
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