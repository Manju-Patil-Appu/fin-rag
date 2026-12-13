import os
import time
from pathlib import Path

import requests
from dotenv import load_dotenv

load_dotenv()
HEADERS = {"User-Agent": os.getenv("SEC_USER_AGENT", "")}
RAW_DIR = Path("data/raw")
RAW_DIR.mkdir(parents=True, exist_ok=True)

# ticker -> CIK (10 digits, zero-padded)
COMPANIES = {
    "AAPL": "0000320193",
    "MSFT": "0000789019",
    "AMZN": "0001018724",
}


def list_10ks(cik: str, n: int = 3) -> list[dict]:
    """Return the n most recent 10-K filings for a company."""
    url = f"https://data.sec.gov/submissions/CIK{cik}.json"
    resp = requests.get(url, headers=HEADERS, timeout=30)
    resp.raise_for_status()
    recent = resp.json()["filings"]["recent"]  # parallel lists, one entry per filing

    filings = []
    for form, acc, doc, report_date in zip(
        recent["form"],
        recent["accessionNumber"],
        recent["primaryDocument"],
        recent["reportDate"],
    ):
        if form == "10-K":
            filings.append({"accession": acc, "doc": doc, "report_date": report_date})
        if len(filings) == n:
            break
    return filings


def download_filing(ticker: str, cik: str, filing: dict) -> None:
    path = RAW_DIR / f"{ticker}_{filing['report_date']}.html"
    if path.exists():
        print(f"skip   {path.name}")
        return

    acc_nodash = filing["accession"].replace("-", "")
    url = f"https://www.sec.gov/Archives/edgar/data/{int(cik)}/{acc_nodash}/{filing['doc']}"
    resp = requests.get(url, headers=HEADERS, timeout=60)
    resp.raise_for_status()
    path.write_bytes(resp.content)
    print(f"saved  {path.name}  ({len(resp.content) / 1e6:.1f} MB)")
    time.sleep(0.3)  # be polite to SEC servers


if __name__ == "__main__":
    assert HEADERS["User-Agent"], "Set SEC_USER_AGENT in your .env file"
    for ticker, cik in COMPANIES.items():
        for filing in list_10ks(cik):
            download_filing(ticker, cik, filing)
            time.sleep(0.3)