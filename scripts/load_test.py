"""Load test against a running service: closed-loop clients at several concurrency levels.

  python scripts/load_test.py --url http://127.0.0.1:8000 --levels 1 2 4 8 --requests 32

Each level sends --requests questions (fixed, seeded sample of the Allganize questions) with that many clients
in flight. Reports latency p50/p95/max, throughput, and the mean generate-batch size read from /metrics.
Writes results/load_test.json. Warm-up requests are sent first and not counted.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import platform
import re
import subprocess
import time
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def batch_stats(text: str) -> tuple[float, float]:
    s = float(re.search(r"^jarag_batch_size_sum ([0-9.e+]+)$", text, re.M).group(1))
    c = float(re.search(r"^jarag_batch_size_count ([0-9.e+]+)$", text, re.M).group(1))
    return s, c


async def level(client, url, questions, conc):
    lat, errors = [], 0
    it = iter(questions)

    async def worker():
        nonlocal errors
        for q in it:
            t = time.perf_counter()
            r = await client.post(f"{url}/ask", json={"question": q}, timeout=600)
            if r.status_code == 200:
                lat.append(time.perf_counter() - t)
            else:
                errors += 1
    t0 = time.perf_counter()
    await asyncio.gather(*[worker() for _ in range(conc)])
    wall = time.perf_counter() - t0
    a = np.array(lat)
    return {"concurrency": conc, "requests": len(questions), "ok": int(len(a)), "errors": errors,
            "wall_s": wall, "throughput_rps": len(a) / wall,
            "latency_p50_s": float(np.percentile(a, 50)), "latency_p95_s": float(np.percentile(a, 95)),
            "latency_max_s": float(a.max())}


async def main_async(a):
    q = pd.read_csv(ROOT / "data" / "allganize" / "rag_evaluation_result.csv")["question"].tolist()
    rng = np.random.default_rng(a.seed)
    out = {"url": a.url, "levels": [], "seed": a.seed}
    async with httpx.AsyncClient() as client:
        ready = (await client.get(f"{a.url}/ready")).json()
        out["index_version"], out["retrieval"] = ready["index_version"], ready["retrieval"]
        for w in rng.choice(q, a.warmup, replace=False):
            await client.post(f"{a.url}/ask", json={"question": w}, timeout=600)
        for conc in a.levels:
            qs = list(rng.choice(q, a.requests, replace=False))
            s0, c0 = batch_stats((await client.get(f"{a.url}/metrics")).text)
            r = await level(client, a.url, qs, conc)
            s1, c1 = batch_stats((await client.get(f"{a.url}/metrics")).text)
            r["mean_batch_size"] = (s1 - s0) / max(c1 - c0, 1)
            out["levels"].append(r)
            print(json.dumps(r), flush=True)
    try:
        gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"],
                             capture_output=True, text=True).stdout.strip()
    except FileNotFoundError:
        gpu = "none"
    out["hardware"] = {"gpu": gpu, "cpu": platform.processor() or platform.machine()}
    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "results" / "load_test.json").write_text(json.dumps(out, indent=2) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("--levels", type=int, nargs="+", default=[1, 2, 4, 8])
    ap.add_argument("--requests", type=int, default=32)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--seed", type=int, default=0)
    asyncio.run(main_async(ap.parse_args()))


if __name__ == "__main__":
    main()
