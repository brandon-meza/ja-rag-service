"""Grade results/e2e/answers.jsonl with the P3 judge (llm-jp-4-8b-instruct, 4-bit) and the P3 threshold.

The threshold (logit(O) - logit(X) > -1.5) was chosen on the dev half of P3's judge calibration
(p3-ja-rag results/judge/calibration.json); it is reused unchanged, not re-tuned on service answers.
  python scripts/e2e_grade.py [--p3-graded /path/to/p3-ja-rag/results/graded/hybrid_answerable.jsonl]
Writes results/e2e/graded.jsonl and results/e2e/metrics.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(ROOT / "src"))
from jarag.keys import gold_page, page_of  # noqa: E402
THRESHOLD = -1.5
NB, SEED = 10_000, 0


def ci(x):
    x = np.asarray(x, float)
    rng = np.random.default_rng(SEED)
    b = x[rng.integers(0, len(x), (NB, len(x)))].mean(axis=1)
    return {"mean": float(x.mean()), "ci": [float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))], "n": int(len(x))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--p3-graded")
    ap.add_argument("--reuse-scores", action="store_true",
                    help="take judge scores from an existing graded.jsonl whose answers are identical, "
                         "instead of running the judge again (use when only the retrieval metrics changed)")
    a = ap.parse_args()
    q = pd.read_csv(ROOT / "data" / "allganize" / "rag_evaluation_result.csv")
    recs = sorted((json.loads(l) for l in open(ROOT / "results" / "e2e" / "answers.jsonl")), key=lambda r: r["qid"])
    assert [r["qid"] for r in recs] == list(range(len(q))), "answers.jsonl must cover every question once"
    versions = {r["index_version"] for r in recs}
    assert len(versions) == 1, f"answers.jsonl mixes index versions {sorted(versions)}"
    for r in recs:   # recomputed from the stored passages, so the gold-key rule is the current one
        gold = gold_page(q.loc[r["qid"], "domain"], q.loc[r["qid"], "target_file_name"], q.loc[r["qid"], "target_page_no"])
        r["page_hit_at_5"] = any(page_of(d, p) == gold for d, p in r["passages"])
    to_judge = [r for r in recs if not r["abstained"]]
    old = {}
    if a.reuse_scores:
        prev = ROOT / "results" / "e2e" / "graded.jsonl"
        old = {x["qid"]: x for x in (json.loads(l) for l in open(prev))}
        for r in to_judge:   # a stored score only counts if it was given to this exact answer
            o = old.get(r["qid"])
            assert o and o["answer"] == r["answer"] and "judge_score" in o, \
                f"qid {r['qid']}: no stored judge score for this answer; run without --reuse-scores"
    if old:
        print(f"reusing {len(to_judge)} stored judge scores")
        for r in to_judge:
            r["judge_score"] = float(old[r["qid"]]["judge_score"])
    else:
        from judge_lib import Judge
        sc = Judge(batch_size=8).scores([(q.loc[r["qid"], "question"], q.loc[r["qid"], "target_answer"], r["answer"])
                                         for r in to_judge])
        for r, s in zip(to_judge, sc):
            r["judge_score"] = float(s)
    for r in recs:
        r["label"] = "abstained" if r["abstained"] else ("correct" if r["judge_score"] > THRESHOLD else "wrong")
    with open(ROOT / "results" / "e2e" / "graded.jsonl", "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    lab = np.array([r["label"] for r in recs])
    m = {"index_version": recs[0]["index_version"], "threshold": THRESHOLD,
         "correct": ci(lab == "correct"), "wrong": ci(lab == "wrong"), "abstained": ci(lab == "abstained"),
         "page_hit_at_5": ci([r["page_hit_at_5"] for r in recs]),
         "median_generation_ms": float(np.median([r["generation_ms"] for r in recs]))}
    if a.p3_graded:
        p3 = {json.loads(l)["qid"]: json.loads(l)["label"] for l in open(a.p3_graded)}
        p3c = np.array([p3[r["qid"]] == "correct" for r in recs], float)
        d = (lab == "correct").astype(float) - p3c
        m["p3_hybrid_correct"] = ci(p3c)
        m["service_minus_p3_correct"] = ci(d)
        m["same_label_as_p3"] = float(np.mean([p3[r["qid"]] == r["label"] for r in recs]))
    (ROOT / "results" / "e2e" / "metrics.json").write_text(json.dumps(m, indent=2) + "\n")
    print(json.dumps(m, indent=2))


if __name__ == "__main__":
    main()
