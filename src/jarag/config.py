"""Service settings. Every value can be set by an environment variable with the prefix JARAG_."""
from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="JARAG_")

    index_dir: Path = Path("index/current")           # a built index version (see scripts/build_index.py)
    retrieval: Literal["hybrid", "bm25"] = "hybrid"     # bm25 = CPU-only mode, no embedding model
    device: str = "cuda"                                # "cpu" for the CPU image
    generator_model: str = "Qwen/Qwen3-4B-Instruct-2507"
    max_new_tokens: int = 384
    context_chunks: int = 5
    candidates_per_retriever: int = 50
    rrf_k: int = 60
    batch_max_size: int = 8                             # micro-batching: requests sharing one generate call
    batch_max_wait_ms: float = 20.0
    max_question_chars: int = 500
    log_level: str = "INFO"
