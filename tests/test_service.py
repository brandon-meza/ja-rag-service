"""Unit and API tests. The generator and embedder are FAKES here only; reported results never use them."""
import asyncio
import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from jarag.config import Settings
from jarag.generate import ABSTAIN, MicroBatcher, parse_answer
from jarag.index import IndexIntegrityError, load_index, write_manifest
from jarag.retrieve import rrf

TOY = [  # toy chunks for tests only
    {"chunk_id": 0, "doc_key": "toy/a.pdf", "title": "テスト文書A", "page": 1, "text": "東京の人口は多い。",
     "index_text": "テスト文書A\n東京の人口は多い。"},
    {"chunk_id": 1, "doc_key": "toy/b.pdf", "title": "テスト文書B", "page": 3, "text": "大阪は食べ物で有名だ。",
     "index_text": "テスト文書B\n大阪は食べ物で有名だ。"},
    {"chunk_id": 2, "doc_key": "toy/c.pdf", "title": "テスト文書C", "page": 2, "text": "京都には寺が多い。",
     "index_text": "テスト文書C\n京都には寺が多い。"},
]


class FakeGenerator:
    """Answers '[1]'-cited text unless the question contains 'なし', then abstains. Records batch sizes."""
    def __init__(self, fail=False):
        self.batches, self.fail = [], fail

    def generate_batch(self, prompts):
        if self.fail:
            raise RuntimeError("boom")
        self.batches.append(len(prompts))
        return [ABSTAIN if "なし" in p[-1]["content"].split("質問:")[-1] else "回答です。[1]" for p in prompts]


def make_index(tmp_path, dense=True):
    d = tmp_path / "idx"
    d.mkdir()
    with open(d / "chunks.jsonl", "w", encoding="utf-8") as f:
        for c in TOY:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    if dense:
        np.save(d / "dense.npy", np.eye(3, dtype="float32"))
    write_manifest(d, {"version_prefix": "test", "embedding_model": "fake"})
    return d


def fake_embedder(text):
    v = np.array([("東京" in text), ("大阪" in text), ("京都" in text)], dtype="float32") + 1e-3
    return v / np.linalg.norm(v)


@pytest.fixture
def client(tmp_path):
    from jarag.app import create_app
    d = make_index(tmp_path)
    gen = FakeGenerator()
    app = create_app(Settings(index_dir=d, retrieval="hybrid", device="cpu"), generator=gen, embedder=fake_embedder)
    with TestClient(app) as c:
        c.gen = gen
        yield c


def test_rrf_merges_and_orders():
    assert rrf([[1, 2, 3], [3, 1]], k=60)[:2] == [1, 3]


def test_parse_answer():
    p = parse_answer("答え。[2] 続き。[9]", k=5)
    assert p["cited"] == [2] and not p["citations_in_range"] and not p["abstained"]
    assert parse_answer(ABSTAIN, 5)["abstained"]


def test_index_checksum_detects_tampering(tmp_path):
    d = make_index(tmp_path)
    assert load_index(d).version.startswith("test-")
    with open(d / "chunks.jsonl", "a", encoding="utf-8") as f:
        f.write("\n")
    with pytest.raises(IndexIntegrityError):
        load_index(d)


def test_bm25_only_index_refused_for_hybrid(tmp_path):
    d = make_index(tmp_path, dense=False)
    with pytest.raises(IndexIntegrityError):
        load_index(d, need_dense=True)
    assert load_index(d, need_dense=False).dense is None


def test_health_ready_metrics(client):
    assert client.get("/health").json() == {"status": "ok"}
    r = client.get("/ready").json()
    assert r["status"] == "ready" and r["index_version"].startswith("test-")
    assert "jarag_index_info" in client.get("/metrics").text


def test_ask_returns_cited_passage(client):
    r = client.post("/ask", json={"question": "京都について", "top_k": 2}, headers={"x-request-id": "abc"})
    assert r.status_code == 200
    j = r.json()
    assert j["request_id"] == "abc" and not j["abstained"]
    assert j["passages"][0]["doc"] == "toy/c.pdf"            # retrieval found the Kyoto chunk first
    assert [c["n"] for c in j["citations"]] == [1]
    assert 'jarag_requests_total{endpoint="ask",status="200"} 1.0' in client.get("/metrics").text


def test_ask_abstains_without_citations(client):
    j = client.post("/ask", json={"question": "情報なし"}).json()
    assert j["abstained"] and j["answer"] == ABSTAIN and j["citations"] == []


@pytest.mark.parametrize("body", [{}, {"question": ""}, {"question": "x", "top_k": 0}, {"question": "x", "top_k": 11}])
def test_ask_validation(client, body):
    assert client.post("/ask", json=body).status_code == 422


def test_question_too_long(client):
    assert client.post("/ask", json={"question": "あ" * 501}).status_code == 422


def test_batcher_groups_concurrent_requests():
    gen = FakeGenerator()

    async def run():
        b = MicroBatcher(gen, max_size=8, max_wait_ms=50)
        b.start()
        out = await asyncio.gather(*[b.submit([{"role": "user", "content": f"質問: q{i}"}]) for i in range(6)])
        await b.stop()
        return out
    out = asyncio.run(run())
    assert len(out) == 6 and sum(gen.batches) == 6 and max(gen.batches) > 1


def test_batcher_failure_reaches_every_request():
    gen = FakeGenerator(fail=True)

    async def run():
        b = MicroBatcher(gen, max_size=4, max_wait_ms=10)
        b.start()
        res = await asyncio.gather(*[b.submit([{"role": "user", "content": "質問: q"}]) for _ in range(3)],
                                   return_exceptions=True)
        await b.stop()
        return res
    assert all(isinstance(r, RuntimeError) for r in asyncio.run(run()))


def test_generation_error_returns_500(tmp_path):
    from jarag.app import create_app
    app = create_app(Settings(index_dir=make_index(tmp_path), retrieval="hybrid", device="cpu"),
                     generator=FakeGenerator(fail=True), embedder=fake_embedder)
    with TestClient(app) as c:
        assert c.post("/ask", json={"question": "東京"}).status_code == 500


def test_parse_answer_without_citation_is_not_in_range():
    assert not parse_answer("回答です。", 5)["citations_in_range"]


class ShortGenerator(FakeGenerator):
    def generate_batch(self, prompts):
        return super().generate_batch(prompts)[:-1]   # one text short


def test_batcher_short_result_fails_instead_of_hanging():
    async def run():
        b = MicroBatcher(ShortGenerator(), max_size=4, max_wait_ms=20)
        b.start()
        res = await asyncio.wait_for(asyncio.gather(
            *[b.submit([{"role": "user", "content": "質問: q"}]) for _ in range(3)], return_exceptions=True), 5)
        await b.stop()
        return res
    assert all(isinstance(r, RuntimeError) for r in asyncio.run(run()))


def test_batcher_survives_a_failing_metrics_callback():
    def bad(n, sec):
        raise ValueError("metrics down")

    async def run():
        b = MicroBatcher(FakeGenerator(), max_size=2, max_wait_ms=5, on_batch=bad)
        b.start()
        first = await asyncio.wait_for(b.submit([{"role": "user", "content": "質問: q"}]), 5)
        second = await asyncio.wait_for(b.submit([{"role": "user", "content": "質問: q"}]), 5)
        await b.stop()
        return first, second
    assert all(isinstance(t, str) for t in asyncio.run(run()))


def test_stop_fails_queued_requests():
    async def run():
        b = MicroBatcher(FakeGenerator(), max_size=2, max_wait_ms=5)   # never started: requests stay queued
        t = asyncio.create_task(b.submit([{"role": "user", "content": "質問: q"}]))
        await asyncio.sleep(0)
        b._task = asyncio.create_task(asyncio.sleep(10))
        await b.stop()
        return await asyncio.gather(t, return_exceptions=True)
    assert isinstance(asyncio.run(run())[0], RuntimeError)


class OutOfRangeGenerator(FakeGenerator):
    def generate_batch(self, prompts):
        return ["回答です。[3]" for _ in prompts]   # cites a passage number that was not given


def test_citation_beyond_returned_passages_is_dropped(tmp_path):
    from jarag.app import create_app
    app = create_app(Settings(index_dir=make_index(tmp_path), retrieval="hybrid", device="cpu",
                              candidates_per_retriever=1), generator=OutOfRangeGenerator(), embedder=fake_embedder)
    with TestClient(app) as c:
        r = c.post("/ask", json={"question": "東京", "top_k": 3})
        assert r.status_code == 200
        assert len(r.json()["passages"]) < 3 and r.json()["citations"] == []


def test_request_counter_counts_every_status(client):
    client.post("/ask", json={"question": "東京"})
    client.post("/ask", json={"question": ""})                 # FastAPI's own 422
    client.post("/ask", json={"question": "あ" * 501})          # handler's 422
    text = client.get("/metrics").text
    assert 'jarag_requests_total{endpoint="ask",status="200"} 1.0' in text
    assert 'jarag_requests_total{endpoint="ask",status="422"} 2.0' in text


def test_gold_key_matches_across_unicode_forms():
    from jarag.keys import gold_page, page_of
    assert gold_page("m", "「（a）」.pdf", 1) == page_of("m/「(a)」.pdf", 1)        # full- vs half-width brackets
    assert gold_page("m", "a.pdf", 1) != page_of("m/a.pdf", 2)
