"""Pinned Hugging Face revisions (commit hashes) of everything the service and its evaluation download.

The hashes are the ones the reported results were produced with. A model id that is not listed (a test fake,
or a model swapped in by JARAG_GENERATOR_MODEL) loads its latest revision.
"""
from __future__ import annotations

DATASET = ("allganize/RAG-Evaluation-Dataset-JA", "c3a756711f108324d6f27f27093ad2c5eb53f7be")

MODELS = {
    "Qwen/Qwen3-4B-Instruct-2507": "cdbee75f17c01a7cc42f958dc650907174af0554",
    "Qwen/Qwen3-0.6B": "c1899de289a04d12100db370d81485cdf75e47ca",
    "cl-nagoya/ruri-v3-310m": "18b60fb8c2b9df296fb4212bb7d23ef94e579cd3",
    "llm-jp/llm-jp-4-8b-instruct": "098f2b2cf33021eba19a6d3582aa3d071ccc0aff",
}


def revision_of(model_id: str) -> str | None:
    return MODELS.get(model_id)
