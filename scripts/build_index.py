"""Build one versioned index from data/corpus/chunks.jsonl and track the build in MLflow (local ./mlruns).

  python scripts/build_index.py                 # hybrid index (dense embeddings on the GPU)
  python scripts/build_index.py --no-dense      # BM25-only index (CPU, CI)
  python scripts/build_index.py --activate      # also point index/current at the new version

Roll back: python scripts/build_index.py --activate-version <older version>   (no rebuild)
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from jarag.index import load_index, write_manifest  # noqa: E402

CFG = json.loads((ROOT / "configs" / "pipeline.json").read_text())


def activate(version: str) -> None:
    target = ROOT / "index" / version
    load_index(target, need_dense=False)                       # refuse to activate a corrupt version
    cur = ROOT / "index" / "current"
    if cur.exists() and not cur.is_symlink():
        raise SystemExit(f"{cur} is a real directory, not a symlink; move it away before activating a version")
    tmp = cur.with_name(f".current.{os.getpid()}")
    tmp.symlink_to(version)
    os.replace(tmp, cur)   # atomic: index/current always points at a complete version
    print("index/current ->", version)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-dense", action="store_true")
    ap.add_argument("--activate", action="store_true")
    ap.add_argument("--activate-version")
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    if a.activate_version:
        return activate(a.activate_version)
    src = ROOT / "data" / "corpus" / "chunks.jsonl"
    tmp = ROOT / "index" / f"_building_{int(time.time())}"
    tmp.mkdir(parents=True)
    shutil.copy(src, tmp / "chunks.jsonl")
    chunks = [json.loads(l) for l in open(src, encoding="utf-8")]
    t0 = time.time()
    extra = {"version_prefix": "bm25" if a.no_dense else "hybrid", "n_chunks": len(chunks),
             "chunk_chars": CFG["chunk_chars"], "chunk_overlap_chars": CFG["chunk_overlap_chars"],
             "built_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    if not a.no_dense:
        import numpy as np
        import torch
        from sentence_transformers import SentenceTransformer
        kw = {"torch_dtype": torch.bfloat16} if a.device.startswith("cuda") else {}
        from jarag.revisions import revision_of
        emb = SentenceTransformer(CFG["embedding_model"], device=a.device, model_kwargs=kw,
                                  revision=revision_of(CFG["embedding_model"]))
        vec = emb.encode([CFG["embedding_doc_prefix"] + c["index_text"] for c in chunks], batch_size=32,
                         normalize_embeddings=True, show_progress_bar=True)
        np.save(tmp / "dense.npy", vec.astype("float32"))
        extra |= {"embedding_model": CFG["embedding_model"], "embedding_dim": int(vec.shape[1]),
                  "embedding_doc_prefix": CFG["embedding_doc_prefix"]}
    extra["build_seconds"] = round(time.time() - t0, 1)
    man = write_manifest(tmp, extra)
    final = ROOT / "index" / man["version"]
    if final.exists():
        shutil.rmtree(tmp)
        print("identical index already exists:", man["version"])
    else:
        tmp.rename(final)
        print("built", man["version"])
    try:
        import mlflow
        mlflow.set_tracking_uri(f"sqlite:///{ROOT / 'mlflow.db'}")
        mlflow.set_experiment("index-builds")
        with mlflow.start_run(run_name=man["version"]):
            mlflow.set_tags({"index_version": man["version"], "kind": extra["version_prefix"]})
            mlflow.log_params({k: v for k, v in man.items() if k != "files"})
            mlflow.log_dict(man, "manifest.json")
    except ImportError:
        print("mlflow not installed; build not tracked")
    if a.activate:
        activate(man["version"])


if __name__ == "__main__":
    main()
