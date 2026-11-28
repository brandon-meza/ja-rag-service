"""Step 1: download the Allganize RAG-Evaluation-Dataset-JA files and its source PDFs.

The dataset ships questions and graded answers, but not the PDFs. documents.csv
lists a public URL for each PDF. Some government sites block scripted clients or
have moved the file, so we try, in order:
  1. the original URL with a normal browser User-Agent,
  2. the Internet Archive (Wayback Machine) copy of the same URL.
Every attempt is logged to data/pdfs/download_log.csv so the reachable set is
documented, not assumed.
"""
import csv
import time
import sys
from pathlib import Path

import pandas as pd
import requests
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from jarag.revisions import DATASET  # noqa: E402
DATA = ROOT / "data"
RAW = DATA / "allganize"
PDF_DIR = DATA / "pdfs"
UA = ("Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/130.0 Safari/537.36")


def fetch(url: str, timeout: int = 60) -> bytes | None:
    """Return the PDF bytes, or None if the response is not a PDF."""
    try:
        r = requests.get(url, headers={"User-Agent": UA}, timeout=timeout, allow_redirects=True)
    except requests.RequestException:
        return None
    if r.status_code == 200 and r.content[:5] == b"%PDF-":
        return r.content
    return None


def wayback_closest(url: str) -> str | None:
    """Ask the Wayback availability API for the closest snapshot (raw bytes via id_)."""
    try:
        snap = requests.get("https://archive.org/wayback/available", params={"url": url},
                            timeout=30).json()["archived_snapshots"]["closest"]
    except (requests.RequestException, KeyError, ValueError):
        return None
    return f"https://web.archive.org/web/{snap['timestamp']}id_/{url}"


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    for f in ["README.md", "documents.csv", "rag_evaluation_result.csv"]:
        hf_hub_download(DATASET[0], f, repo_type="dataset", local_dir=RAW, revision=DATASET[1])

    docs = pd.read_csv(RAW / "documents.csv")
    log_path = PDF_DIR / "download_log.csv"
    # Keep the source recorded on an earlier run when a file is already on disk.
    prev = {}
    if log_path.exists():
        for r in csv.DictReader(open(log_path)):
            prev[(r["domain"], r["file_name"])] = r["source"]
    log_rows = []
    for _, d in docs.iterrows():
        # file_name repeats across domains (e.g. 01.pdf), so key by domain too.
        out = PDF_DIR / d["domain"] / d["file_name"]
        out.parent.mkdir(parents=True, exist_ok=True)
        source = None
        if out.exists() and out.stat().st_size > 0:
            source = prev.get((d["domain"], d["file_name"]), "cached")
        if source is None:
            for label, url in [("original", d["url"]),
                               ("wayback", f"https://web.archive.org/web/2024id_/{d['url']}"),
                               ("wayback", wayback_closest(d["url"]))]:
                blob = fetch(url) if url else None
                if blob is not None:
                    out.write_bytes(blob)
                    source = label
                    break
                time.sleep(1)
        log_rows.append({"domain": d["domain"], "file_name": d["file_name"], "url": d["url"],
                         "source": source or "missing",
                         "bytes": out.stat().st_size if out.exists() else 0})
        print(log_rows[-1]["domain"], log_rows[-1]["file_name"], log_rows[-1]["source"])

    with open(log_path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(log_rows[0]))
        w.writeheader()
        w.writerows(log_rows)
    got = sum(r["source"] != "missing" for r in log_rows)
    print(f"PDFs available: {got} / {len(log_rows)}")


if __name__ == "__main__":
    main()
