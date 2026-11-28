"""Hybrid retrieval (BM25 + dense, merged by Reciprocal Rank Fusion), as in the evaluated P3 pipeline."""
from __future__ import annotations

import numpy as np
from rank_bm25 import BM25Okapi

QUERY_PREFIX = "検索クエリ: "   # ruri-v3 query prefix (documents were embedded with "検索文書: ")


class Bm25:
    def __init__(self, texts: list[str]):
        from fugashi import Tagger
        self.tagger = Tagger()
        self.index = BM25Okapi([self.tok(t) for t in texts])

    def tok(self, text: str) -> list[str]:
        return [w.surface.lower() for w in self.tagger(text) if w.feature.pos1 not in ("補助記号", "空白")]

    def scores(self, query: str) -> np.ndarray:
        return self.index.get_scores(self.tok(query))


def rrf(rank_lists: list[list[int]], k: int) -> list[int]:
    """Reciprocal Rank Fusion: score(d) = sum over lists of 1 / (k + rank). Ties keep first-seen order."""
    score: dict[int, float] = {}
    for ranks in rank_lists:
        for r, cid in enumerate(ranks, start=1):
            score[cid] = score.get(cid, 0.0) + 1.0 / (k + r)
    return sorted(score, key=lambda c: -score[c])


class Retriever:
    def __init__(self, index, mode: str = "hybrid", embedder=None, n_cand: int = 50, rrf_k: int = 60):
        self.index, self.mode, self.n_cand, self.rrf_k = index, mode, n_cand, rrf_k
        self.bm25 = Bm25([c["index_text"] for c in index.chunks])
        self.embedder = embedder
        if mode == "hybrid" and (embedder is None or index.dense is None):
            raise ValueError("hybrid retrieval needs an embedder and an index with dense.npy")

    def search(self, query: str, k: int) -> list[int]:
        bm = self.bm25.scores(query)
        bm_rank = list(np.argsort(-bm, kind="stable")[: self.n_cand])
        if self.mode == "bm25":
            return [int(c) for c in bm_rank[:k]]
        q = self.embedder(QUERY_PREFIX + query)                  # (dim,) normalised
        de = self.index.dense @ q
        de_rank = list(np.argsort(-de, kind="stable")[: self.n_cand])
        return [int(c) for c in rrf([bm_rank, de_rank], self.rrf_k)[:k]]
