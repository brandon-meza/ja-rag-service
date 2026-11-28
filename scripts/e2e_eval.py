"""End-to-end eval of the RUNNING service: ask all Allganize questions through HTTP, save every response.

  python scripts/e2e_eval.py --url http://127.0.0.1:8000 --concurrency 8      # -> results/e2e/answers.jsonl
  python scripts/e2e_grade.py                                                 # judge, after stopping the service

Resumable: questions already in answers.jsonl are skipped.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

import httpx
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from jarag.keys import gold_page, page_of  # noqa: E402

OUT = ROOT / "results" / "e2e" / "answers.jsonl"


async def main_async(a):
    q = pd.read_csv(ROOT / "data" / "allganize" / "rag_evaluation_result.csv")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    old = [json.loads(l) for l in open(OUT)] if OUT.exists() else []
    done = {r["qid"] for r in old}
    if old:   # a resumed run must talk to the same index version, or the file would mix two indexes
        served = httpx.get(f"{a.url}/ready", timeout=30).json()["index_version"]
        stored = {r["index_version"] for r in old}
        assert stored == {served}, f"answers.jsonl holds index {sorted(stored)}, the service serves {served}"

    todo = [i for i in range(len(q)) if i not in done]
    lock = asyncio.Lock()
    it = iter(todo)

    async def worker(client):
        for i in it:
            r = await client.post(f"{a.url}/ask", json={"question": q.loc[i, "question"]},
                                  headers={"x-request-id": f"e2e-{i}"}, timeout=900)
            r.raise_for_status()
            j = r.json()
            gold = gold_page(q.loc[i, "domain"], q.loc[i, "target_file_name"], q.loc[i, "target_page_no"])
            rec = {"qid": i, "answer": j["answer"], "abstained": j["abstained"],
                   "cited": [c["n"] for c in j["citations"]],
                   "passages": [[p["doc"], p["page"]] for p in j["passages"]],
                   "page_hit_at_5": any(page_of(p["doc"], p["page"]) == gold for p in j["passages"]),
                   "index_version": j["index_version"], "retrieval_ms": j["retrieval_ms"],
                   "generation_ms": j["generation_ms"]}
            async with lock:
                with open(OUT, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    async with httpx.AsyncClient() as client:
        await asyncio.gather(*[worker(client) for _ in range(a.concurrency)])
    print("answers:", sum(1 for _ in open(OUT)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--concurrency", type=int, default=8)
    asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    main()
