"""Step 2: turn the PDFs into a searchable list of text chunks.

Choices (see README "Design choices"):
- Text is extracted page by page with PyMuPDF. No OCR, so scanned pages and
  text inside images are lost. This is measured, not hidden: pages with almost
  no text are counted and reported.
- Each page is cut into overlapping windows of CHUNK_CHARS characters
  (overlap OVERLAP_CHARS). Chunks never cross a page boundary, so every chunk
  has one (document, page) address. That address is what the dataset labels
  as the answer location, so retrieval can be scored without an LLM.
- The document title is put in front of every chunk. Many chunks do not say
  what document they come from; the title gives the retriever that context.
"""
import json
import re
from pathlib import Path

import pandas as pd
import pymupdf

ROOT = Path(__file__).resolve().parents[1]
CFG = json.loads((ROOT / "configs" / "pipeline.json").read_text())
PDF_DIR = ROOT / "data" / "pdfs"
OUT = ROOT / "data" / "corpus"


def clean(text: str) -> str:
    """Collapse PDF line breaks and repeated spaces into single spaces."""
    text = text.replace("\u3000", " ")  # full-width space
    text = re.sub(r"\s*\n\s*", " ", text)
    return re.sub(r" {2,}", " ", text).strip()


def windows(text: str, size: int, overlap: int) -> list[str]:
    if len(text) <= size:
        return [text] if text else []
    step = size - overlap
    out = []
    for start in range(0, len(text), step):
        out.append(text[start:start + size])
        if start + size >= len(text):
            break
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    docs = pd.read_csv(ROOT / "data" / "allganize" / "documents.csv")
    size, overlap = CFG["chunk_chars"], CFG["chunk_overlap_chars"]
    chunks, page_rows = [], []
    missing = [f"{d['domain']}/{d['file_name']}" for _, d in docs.iterrows()
               if not (PDF_DIR / d["domain"] / d["file_name"]).is_file()]
    if missing:   # fetch_data.py logs unreachable PDFs as 'missing'; stop here with the list, not a stack trace
        raise SystemExit(f"{len(missing)} PDF(s) not downloaded (see data/pdfs/download_log.csv): {missing}")
    for _, d in docs.iterrows():
        pdf = pymupdf.open(PDF_DIR / d["domain"] / d["file_name"])
        for pno, page in enumerate(pdf, start=1):  # dataset page numbers are 1-based
            text = clean(page.get_text())
            page_rows.append({"domain": d["domain"], "file_name": d["file_name"],
                              "page": pno, "chars": len(text)})
            for j, w in enumerate(windows(text, size, overlap)):
                chunks.append({
                    "chunk_id": len(chunks),
                    "doc_key": f"{d['domain']}/{d['file_name']}",
                    "domain": d["domain"], "file_name": d["file_name"],
                    "title": d["title"], "page": pno, "part": j,
                    "text": w,
                    "index_text": f"{d['title']}\n{w}",
                })
    with open(OUT / "chunks.jsonl", "w") as fh:
        for c in chunks:
            fh.write(json.dumps(c, ensure_ascii=False) + "\n")
    pages = pd.DataFrame(page_rows)
    pages.to_csv(OUT / "pages.csv", index=False)
    stats = {
        "n_documents": int(len(docs)),
        "n_pages": int(len(pages)),
        "n_pages_under_50_chars": int((pages["chars"] < 50).sum()),
        "n_chunks": len(chunks),
        "chunk_chars": size, "chunk_overlap_chars": overlap,
    }
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "corpus_stats.json").write_text(json.dumps(stats, indent=2))
    print(stats)


if __name__ == "__main__":
    main()
