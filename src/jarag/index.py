"""Versioned retrieval index: chunks + dense embeddings + a manifest with SHA-256 of every file.

Layout of one version:  index/<version>/{chunks.jsonl, dense.npy (optional), manifest.json}
The service loads one version (JARAG_INDEX_DIR) and refuses to start if any checksum differs.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np


class IndexIntegrityError(RuntimeError):
    pass


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


@dataclass
class Index:
    version: str
    chunks: list[dict]
    dense: np.ndarray | None          # (n_chunks, dim) float32, L2-normalised; None in BM25-only indexes
    manifest: dict


def load_index(path: Path, need_dense: bool = True) -> Index:
    path = Path(path)
    mpath = path / "manifest.json"
    if not mpath.exists():
        raise IndexIntegrityError(f"no manifest.json in {path}")
    man = json.loads(mpath.read_text())
    for name, expected in man["files"].items():
        f = path / name
        if not f.exists():
            raise IndexIntegrityError(f"missing file {name} in {path}")
        got = sha256_file(f)
        if got != expected:
            raise IndexIntegrityError(f"checksum mismatch for {name}: manifest {expected[:12]}, file {got[:12]}")
    chunks = [json.loads(line) for line in open(path / "chunks.jsonl", encoding="utf-8")]
    dense = None
    if (path / "dense.npy").exists():
        dense = np.load(path / "dense.npy").astype(np.float32)
        if dense.shape[0] != len(chunks):
            raise IndexIntegrityError(f"dense rows {dense.shape[0]} != chunks {len(chunks)}")
    elif need_dense:
        raise IndexIntegrityError(f"{path} has no dense.npy; use JARAG_RETRIEVAL=bm25 or rebuild with embeddings")
    return Index(version=man["version"], chunks=chunks, dense=dense, manifest=man)


def write_manifest(path: Path, extra: dict) -> dict:
    extra = dict(extra)  # do not modify the caller's dict
    files = {p.name: sha256_file(p) for p in sorted(path.iterdir()) if p.name != "manifest.json"}
    digest = hashlib.sha256("".join(f"{k}:{v}" for k, v in files.items()).encode()).hexdigest()[:12]
    man = {"version": extra.pop("version_prefix", "v") + "-" + digest, "files": files, **extra}
    (path / "manifest.json").write_text(json.dumps(man, indent=2, ensure_ascii=False) + "\n")
    return man
