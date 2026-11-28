### Retrieval (no LLM): answer page in the top 5, all questions

| Retrieval | Service | Evaluated P3 pipeline | Same top-5 set as P3 | Mean retrieval time |
|---|---|---|---|---|
| Hybrid (BM25 + dense, RRF) | 80.7% | 81.3% | 84.3% | 46 ms |
| BM25 only (CPU, CI) | 74.7% | — | — | 25 ms |

Questions: 300. Index version `hybrid-6822f3a88a74`.

### End to end, through the HTTP API (judge: llm-jp-4-8b-instruct, P3 threshold)

| | Service | Evaluated P3 pipeline (hybrid) |
|---|---|---|
| Correct | 62.7% [57.3%, 68.0%] | 64.3% [59.0%, 69.7%] |
| Wrong | 15.0% [11.0%, 19.3%] | — |
| Abstained | 22.3% [17.7%, 27.0%] | — |

Paired difference, service minus P3, correct: -1.7 points [-4.0, +0.7] (95% bootstrap, same questions). Same label as P3 on 94.7% of questions.

### Load test (NVIDIA GeForce RTX 5060 Ti, 595.84; closed-loop clients; index `hybrid-6822f3a88a74`)

| Concurrent clients | Requests | Throughput (req/s) | p50 latency | p95 latency | Mean batch size | Errors |
|---|---|---|---|---|---|---|
| 1 | 32 | 0.23 | 3.6 s | 10.0 s | 1.0 | 0 |
| 2 | 32 | 0.21 | 11.0 s | 13.3 s | 2.0 | 0 |
| 4 | 32 | 0.23 | 18.8 s | 25.8 s | 2.5 | 0 |
| 8 | 32 | 0.37 | 22.1 s | 24.5 s | 4.0 | 0 |

### Generator alone: the same prompts one at a time vs as one batch

| Prompts | Prompt tokens (min-max) | One at a time | One batch | Speed-up | Same answer text in both |
|---|---|---|---|---|---|
| 8 | 1525-1871 | 27.4 s | 19.6 s | 1.40x | 4 of 8 |

