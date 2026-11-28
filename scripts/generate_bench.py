"""Why does throughput scale so little with concurrency? Time the generator alone on the same prompts:
one at a time vs one batch, counting generated tokens. Writes results/generate_bench.json. Needs the GPU free.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from jarag.config import Settings  # noqa: E402
from jarag.generate import HFGenerator, build_prompt  # noqa: E402
from jarag.index import load_index  # noqa: E402
from jarag.retrieve import Retriever  # noqa: E402


def main(n=8, seed=0):
    s = Settings()
    idx = load_index(ROOT / "index" / "current", need_dense=False)
    r = Retriever(idx, "bm25")
    q = pd.read_csv(ROOT / "data" / "allganize" / "rag_evaluation_result.csv")["question"]
    qs = list(np.random.default_rng(seed).choice(q, n, replace=False))
    prompts = [build_prompt(x, [idx.chunks[i] for i in r.search(x, s.context_chunks)]) for x in qs]
    g = HFGenerator(s.generator_model, "cuda", s.max_new_tokens)
    g.generate_batch(prompts[:1])  # warm-up
    torch = g.torch
    ntok = lambda texts: [len(g.tok(t, add_special_tokens=False)["input_ids"]) for t in texts]
    out = {"n_prompts": n, "max_new_tokens": s.max_new_tokens, "prompt_tokens": [
        len(g.tok.apply_chat_template(p, add_generation_prompt=True, tokenize=True, return_dict=True)["input_ids"]) for p in prompts]}
    torch.cuda.synchronize(); t = time.perf_counter()
    single = [g.generate_batch([p])[0] for p in prompts]
    torch.cuda.synchronize(); out["sequential_s"] = time.perf_counter() - t
    torch.cuda.synchronize(); t = time.perf_counter()
    batch = g.generate_batch(prompts)
    torch.cuda.synchronize(); out["batched_s"] = time.perf_counter() - t
    out["sequential_new_tokens"], out["batched_new_tokens"] = ntok(single), ntok(batch)
    out["same_text_single_vs_batched"] = sum(a == b for a, b in zip(single, batch))
    out["speedup"] = out["sequential_s"] / out["batched_s"]
    out["sequential_tokens_per_s"] = sum(out["sequential_new_tokens"]) / out["sequential_s"]
    out["batched_tokens_per_s"] = sum(out["batched_new_tokens"]) / out["batched_s"]
    (ROOT / "results" / "generate_bench.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
