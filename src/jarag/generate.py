"""Cite-or-abstain generation (prompt and parsing as in the evaluated P3 pipeline) and an async micro-batcher."""
from __future__ import annotations

import asyncio
import re
import time
from dataclasses import dataclass, field

ABSTAIN = "見つかりません"
SYSTEM = (
    "あなたは企業文書の質問に答えるアシスタントです。次のルールを必ず守ってください。\n"
    "1. 与えられた資料に書かれている情報だけを使って答えてください。自分の知識で補わないでください。\n"
    "2. 各文の末尾に、根拠にした資料の番号を [1] のように付けてください。\n"
    f"3. 資料に答えが書かれていない場合は、「{ABSTAIN}」とだけ答えてください。推測はしないでください。\n"
    "4. 日本語で、簡潔に答えてください。"
)


def build_prompt(question: str, passages: list[dict]) -> list[dict]:
    blocks = [f"[{i}] （{p['title']}、{p['page']}ページ）\n{p['text']}" for i, p in enumerate(passages, 1)]
    user = "資料:\n" + "\n\n".join(blocks) + f"\n\n質問: {question}"
    return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]


def parse_answer(text: str, k: int) -> dict:
    cited = sorted({int(n) for n in re.findall(r"\[(\d+)\]", text)})
    body = re.sub(r"\[\d+\]", "", text).strip()
    return {"abstained": body.startswith(ABSTAIN), "cited": [c for c in cited if 1 <= c <= k],
            "citations_in_range": bool(cited) and all(1 <= c <= k for c in cited)}   # no citation is not "in range"


class HFGenerator:
    """Greedy decoding with transformers (bf16, SDPA). One instance owns the GPU."""

    def __init__(self, model_id: str, device: str = "cuda", max_new_tokens: int = 384):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch, self.device, self.max_new_tokens = torch, device, max_new_tokens
        from .revisions import revision_of
        rev = revision_of(model_id)
        self.tok = AutoTokenizer.from_pretrained(model_id, padding_side="left", revision=rev)
        dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(model_id, revision=rev, dtype=dtype, device_map=device,
                                                          attn_implementation="sdpa").eval()
        self.model_id = model_id

    def generate_batch(self, prompts: list[list[dict]]) -> list[str]:
        # enable_thinking=False: Qwen3 hybrid models (e.g. Qwen3-0.6B in the CPU image) answer directly instead of
        # writing a <think> block. The rendered prompt of Qwen3-4B-Instruct-2507 is unchanged by it (checked).
        enc = self.tok.apply_chat_template(prompts, add_generation_prompt=True, return_tensors="pt", padding=True,
                                           return_dict=True, enable_thinking=False).to(self.device)
        with self.torch.no_grad():
            out = self.model.generate(**enc, max_new_tokens=self.max_new_tokens, do_sample=False,
                                      temperature=None, top_p=None, top_k=None)
        return [t.strip() for t in self.tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)]


@dataclass
class _Job:
    prompt: list[dict]
    fut: asyncio.Future
    t_enq: float = field(default_factory=time.perf_counter)


class MicroBatcher:
    """Collect concurrent requests for up to max_wait_ms (or max_size jobs) and run them as one batch
    in a worker thread, so the event loop never blocks on the GPU. Every submitted request gets an answer or
    an exception: a short batch result, a failing callback, a crash of the loop or stop() never leave one
    waiting."""

    def __init__(self, generator, max_size: int = 8, max_wait_ms: float = 20.0, on_batch=None, on_dead=None):
        self.gen, self.max_size, self.max_wait = generator, max_size, max_wait_ms / 1000
        self.q: asyncio.Queue[_Job] = asyncio.Queue()
        self.on_batch = on_batch or (lambda n, s: None)
        self.on_dead = on_dead or (lambda e: None)
        self._task: asyncio.Task | None = None

    def start(self):
        self._task = asyncio.create_task(self._loop())
        self._task.add_done_callback(self._loop_ended)

    def _loop_ended(self, task: asyncio.Task):
        err = RuntimeError("batcher stopped") if task.cancelled() else (task.exception() or RuntimeError("batcher ended"))
        self._fail_queued(err)
        if not task.cancelled():
            self.on_dead(err)

    def _fail_queued(self, err: BaseException):
        while not self.q.empty():
            j = self.q.get_nowait()
            if not j.fut.done():
                j.fut.set_exception(err)

    async def stop(self):
        if self._task:
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                pass
            self._fail_queued(RuntimeError("batcher stopped"))

    async def submit(self, prompt: list[dict]) -> str:
        fut = asyncio.get_running_loop().create_future()
        await self.q.put(_Job(prompt, fut))
        return await fut

    async def _loop(self):
        loop = asyncio.get_running_loop()
        while True:
            jobs = [await self.q.get()]
            deadline = time.perf_counter() + self.max_wait
            while len(jobs) < self.max_size:
                left = deadline - time.perf_counter()
                if left <= 0:
                    break
                try:
                    jobs.append(await asyncio.wait_for(self.q.get(), left))
                except asyncio.TimeoutError:
                    break
            t0 = time.perf_counter()
            try:
                texts = await loop.run_in_executor(None, self.gen.generate_batch, [j.prompt for j in jobs])
                if len(texts) != len(jobs):
                    raise RuntimeError(f"generator returned {len(texts)} texts for {len(jobs)} prompts")
                for j, t in zip(jobs, texts):
                    if not j.fut.done():
                        j.fut.set_result(t)
            except asyncio.CancelledError:
                for j in jobs:
                    if not j.fut.done():
                        j.fut.set_exception(RuntimeError("batcher stopped"))
                raise
            except Exception as e:  # one failure fails the whole batch, never hangs a request
                for j in jobs:
                    if not j.fut.done():
                        j.fut.set_exception(e)
            try:
                self.on_batch(len(jobs), time.perf_counter() - t0)
            except Exception:   # a metrics callback must never stop the batcher
                pass
