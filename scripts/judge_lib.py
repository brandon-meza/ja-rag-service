"""The local LLM judge, shared by the calibration step and the grading step.

The judge reads (question, reference answer, candidate answer) and says "O"
(correct) or "X" (wrong). Instead of letting it write text, we read the
model's next-token scores for "O" and "X" in one forward pass:
    score = logit("O") - logit("X")
A higher score means the judge is more sure the answer is correct. This is
fast (no sampling), deterministic, and gives a continuous score, so the
decision threshold can be tuned on labelled data instead of guessed.

The judge model (llm-jp-4-8b-instruct) is from a different model family than
the answer generator (Qwen3), which lowers the risk of a judge preferring its
own style of answer. It is loaded in 4-bit (NF4) so it fits next to nothing
else on a 16 GB card.
"""
import json
import sys
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from jarag.revisions import revision_of  # noqa: E402
CFG = json.loads((ROOT / "configs" / "pipeline.json").read_text())

JUDGE_INSTRUCTIONS = (
    "あなたは質問応答システムの採点者です。質問、正解、採点対象の回答が与えられます。\n"
    "回答が正解と同じ内容を述べていて、重要な事実（数値、名称、条件）に誤りがなければ O、"
    "そうでなければ X と判定してください。\n"
    "回答が「見つかりません」などで質問に答えていない場合は X です。\n"
    "O か X の1文字だけを出力してください。"
)
# llm-jp-4 uses a channel-based chat format. Opening the "final" channel
# directly asks for the answer without a reasoning section first.
ANSWER_PREFIX = "<|channel|>final<|message|>"


class Judge:
    def __init__(self, batch_size: int = 8):
        name = CFG["judge_model"]
        rev = revision_of(name)
        self.tok = AutoTokenizer.from_pretrained(name, padding_side="left", revision=rev)
        quant = None
        if CFG["judge_4bit"]:
            quant = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                       bnb_4bit_compute_dtype=torch.bfloat16)
        self.model = AutoModelForCausalLM.from_pretrained(
            name, revision=rev, dtype=torch.bfloat16, quantization_config=quant, device_map="cuda",
            attn_implementation="sdpa")
        self.model.eval()
        self.id_o = self.tok.encode("O", add_special_tokens=False)
        self.id_x = self.tok.encode("X", add_special_tokens=False)
        assert len(self.id_o) == 1 and len(self.id_x) == 1, "O/X must be single tokens"
        self.id_o, self.id_x = self.id_o[0], self.id_x[0]
        self.batch_size = batch_size

    def prompt(self, question: str, reference: str, answer: str) -> str:
        user = f"質問: {question}\n\n正解: {reference}\n\n回答: {answer}"
        msgs = [{"role": "system", "content": JUDGE_INSTRUCTIONS}, {"role": "user", "content": user}]
        text = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        return text + ANSWER_PREFIX

    @torch.no_grad()
    def scores(self, items: list[tuple[str, str, str]]) -> list[float]:
        """items = [(question, reference, answer), ...] -> logit(O) - logit(X) per item."""
        prompts = [self.prompt(*it) for it in items]
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i]))  # less padding
        out = [0.0] * len(prompts)
        for b in range(0, len(order), self.batch_size):
            idx = order[b:b + self.batch_size]
            enc = self.tok([prompts[i] for i in idx], return_tensors="pt", padding=True,
                           add_special_tokens=False).to("cuda")
            logits = self.model(**enc, logits_to_keep=1).logits[:, -1, :].float()
            diff = (logits[:, self.id_o] - logits[:, self.id_x]).cpu().tolist()
            for i, d in zip(idx, diff):
                out[i] = d
        return out
