"""Retrieval regression eval (no LLM): answer-page hit@k on the Allganize questions, with the service's own code.

  python scripts/regression_eval.py --mode bm25 --check      # CI: fails (exit 1) if below configs/regression_floor.json
  python scripts/regression_eval.py --mode hybrid --compare-p3 /path/to/p3-ja-rag/results/retrieval/hybrid_answerable.jsonl

A hit means a retrieved chunk lies on the labelled answer page (target_file_name, target_page_no), as in P3.
Writes results/regression_<mode>.json and logs a run to MLflow (sqlite:///mlflow.db) if mlflow is installed.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from jarag.index import load_index  # noqa: E402
from jarag.config import Settings  # noqa: E402
from jarag.keys import gold_page, page_of  # noqa: E402
from jarag.retrieve import Retriever  # noqa: E402

K = 5


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["bm25", "hybrid"], default="bm25")
    ap.add_argument("--index-dir", default=str(ROOT / "index" / "current"))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--check", action="store_true", help="exit 1 if hit@5 is below the stored floor")
    ap.add_argument("--compare-p3", help="P3 retrieval jsonl to compare chunk ids with")
    a = ap.parse_args()
    q = pd.read_csv(ROOT / "data" / "allganize" / "rag_evaluation_result.csv")
    idx = load_index(Path(a.index_dir), need_dense=(a.mode == "hybrid"))
    emb = None
    if a.mode == "hybrid":
        from jarag.app import _real_embedder
        emb = _real_embedder(idx.manifest["embedding_model"], a.device)
    s = Settings()   # the same retrieval settings (and JARAG_* overrides) the service uses
    r = Retriever(idx, a.mode, emb, s.candidates_per_retriever, s.rrf_k)
    t0 = time.perf_counter()
    rows = []
    for i, row in q.iterrows():
        ids = r.search(row["question"], K)
        gold = gold_page(row["domain"], row["target_file_name"], row["target_page_no"])
        got = [page_of(idx.chunks[c]["doc_key"], idx.chunks[c]["page"]) for c in ids]
        rows.append({"qid": int(i), "chunk_ids": ids, "page_hit": gold in got,
                     "doc_hit": any(d == gold[0] for d, _ in got)})
    sec = time.perf_counter() - t0
    out = {"mode": a.mode, "index_version": idx.version, "n_questions": len(rows), "k": K,
           "candidates_per_retriever": s.candidates_per_retriever, "rrf_k": s.rrf_k,
           "page_hit_at_k": sum(x["page_hit"] for x in rows) / len(rows),
           "doc_hit_at_k": sum(x["doc_hit"] for x in rows) / len(rows),
           "mean_retrieval_ms": 1000 * sec / len(rows)}
    if a.compare_p3:
        p3 = {json.loads(l)["qid"]: json.loads(l) for l in open(a.compare_p3)}
        same = [x["chunk_ids"] == p3[x["qid"]]["chunk_ids"][:K] for x in rows]
        same_set = [set(x["chunk_ids"]) == set(p3[x["qid"]]["chunk_ids"][:K]) for x in rows]
        p3_hit = sum(any(p3[x["qid"]]["page_hit"][:K]) for x in rows) / len(rows)
        out |= {"p3_page_hit_at_k": p3_hit, "same_top5_order_as_p3": sum(same) / len(rows),
                "same_top5_set_as_p3": sum(same_set) / len(rows)}
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / f"regression_{a.mode}.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))
    try:
        import mlflow
        mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlflow.db'}")
        mlflow.set_experiment("regression-evals")
        with mlflow.start_run(run_name=f"{a.mode}-{idx.version}"):
            mlflow.set_tags({"index_version": idx.version, "mode": a.mode})
            mlflow.log_metrics({k: v for k, v in out.items() if isinstance(v, float)})
    except ImportError:
        pass
    if a.check:
        floor = json.loads((ROOT / "configs" / "regression_floor.json").read_text())[a.mode]
        if out["page_hit_at_k"] < floor:
            print(f"REGRESSION: page_hit@{K} {out['page_hit_at_k']:.3f} < floor {floor:.3f}")
            sys.exit(1)
        print(f"ok: page_hit@{K} {out['page_hit_at_k']:.3f} >= floor {floor:.3f}")


if __name__ == "__main__":
    main()
