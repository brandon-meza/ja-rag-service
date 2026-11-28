"""Fill the README block <!-- BEGIN RESULTS --> ... <!-- END RESULTS --> from results/*.json. Never edit it by hand."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"


def pct(x):
    return f"{100 * x:.1f}%"


def ci(d):
    return f"{pct(d['mean'])} [{pct(d['ci'][0])}, {pct(d['ci'][1])}]"


def load(name):
    p = R / name
    return json.loads(p.read_text()) if p.exists() else None


def block() -> str:
    L = []
    h, b = load("regression_hybrid.json"), load("regression_bm25.json")
    if h or b:
        L += ["### Retrieval (no LLM): answer page in the top 5, all questions", "",
              "| Retrieval | Service | Evaluated P3 pipeline | Same top-5 set as P3 | Mean retrieval time |",
              "|---|---|---|---|---|"]
        if h:
            L.append(f"| Hybrid (BM25 + dense, RRF) | {pct(h['page_hit_at_k'])} | {pct(h.get('p3_page_hit_at_k', float('nan')))} | "
                     f"{pct(h.get('same_top5_set_as_p3', float('nan')))} | {h['mean_retrieval_ms']:.0f} ms |")
        if b:
            L.append(f"| BM25 only (CPU, CI) | {pct(b['page_hit_at_k'])} | — | — | {b['mean_retrieval_ms']:.0f} ms |")
        L += ["", f"Questions: {(h or b)['n_questions']}. Index version `{(h or b)['index_version']}`.", ""]
    e = load("e2e/metrics.json")
    if e:
        L += ["### End to end, through the HTTP API (judge: llm-jp-4-8b-instruct, P3 threshold)", "",
              "| | Service | Evaluated P3 pipeline (hybrid) |", "|---|---|---|",
              f"| Correct | {ci(e['correct'])} | {ci(e['p3_hybrid_correct']) if 'p3_hybrid_correct' in e else '—'} |",
              f"| Wrong | {ci(e['wrong'])} | — |", f"| Abstained | {ci(e['abstained'])} | — |"]
        if "service_minus_p3_correct" in e:
            d = e["service_minus_p3_correct"]
            L += ["", f"Paired difference, service minus P3, correct: {100 * d['mean']:+.1f} points "
                      f"[{100 * d['ci'][0]:+.1f}, {100 * d['ci'][1]:+.1f}] (95% bootstrap, same questions). "
                      f"Same label as P3 on {pct(e['same_label_as_p3'])} of questions."]
        L += [""]
    lt = load("load_test.json")
    if lt:
        L += [f"### Load test ({lt['hardware']['gpu']}; closed-loop clients; index `{lt['index_version']}`)", "",
              "| Concurrent clients | Requests | Throughput (req/s) | p50 latency | p95 latency | Mean batch size | Errors |",
              "|---|---|---|---|---|---|---|"]
        for r in lt["levels"]:
            L.append(f"| {r['concurrency']} | {r['ok']} | {r['throughput_rps']:.2f} | {r['latency_p50_s']:.1f} s | "
                     f"{r['latency_p95_s']:.1f} s | {r['mean_batch_size']:.1f} | {r['errors']} |")
        L.append("")
    gb = load("generate_bench.json")
    if gb:
        L += ["### Generator alone: the same prompts one at a time vs as one batch", "",
              "| Prompts | Prompt tokens (min-max) | One at a time | One batch | Speed-up | Same answer text in both |",
              "|---|---|---|---|---|---|",
              f"| {gb['n_prompts']} | {min(gb['prompt_tokens'])}-{max(gb['prompt_tokens'])} | {gb['sequential_s']:.1f} s | "
              f"{gb['batched_s']:.1f} s | {gb['speedup']:.2f}x | {gb['same_text_single_vs_batched']} of {gb['n_prompts']} |", ""]
    return "\n".join(L) + "\n"


def main():
    md = block()
    (R / "results_table.md").write_text(md)
    rd = ROOT / "README.md"
    if rd.exists():
        t = rd.read_text()
        a, b = "<!-- BEGIN RESULTS -->", "<!-- END RESULTS -->"
        if a in t and b in t:
            rd.write_text(t.split(a)[0] + a + "\n" + md + b + t.split(b)[1])
    print(md)


if __name__ == "__main__":
    main()
