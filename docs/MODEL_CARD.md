# Model card — ja-rag-service

## Intended use
Answer questions in Japanese about a fixed set of public documents (finance, IT, manufacturing, public sector,
retail reports), citing the passages used, or reply 見つかりません when the passages do not contain the answer.
It is a demonstration of a measured, operable RAG service; it is not a source of financial, legal or medical advice.

## Components
| Part | Model / method | Licence |
|---|---|---|
| Keyword retrieval | BM25 over MeCab tokens (fugashi + unidic-lite) | — |
| Dense retrieval | cl-nagoya/ruri-v3-310m, cosine similarity, float32 scoring | Apache-2.0 |
| Fusion | Reciprocal Rank Fusion, k = 60, 50 candidates per retriever | — |
| Generator (GPU image) | Qwen/Qwen3-4B-Instruct-2507, bf16, greedy, max 384 new tokens | Apache-2.0 |
| Generator (CPU image) | Qwen/Qwen3-0.6B, float32, greedy — not evaluated | Apache-2.0 |
| Judge (evaluation only) | llm-jp/llm-jp-4-8b-instruct, 4-bit NF4, score = logit(O) − logit(X) | Apache-2.0 |

## Data
- Corpus: the PDFs listed by allganize/RAG-Evaluation-Dataset-JA (MIT), text extracted per page with PyMuPDF
  (no OCR), 400-character windows with 100 characters of overlap, the document title in front of every chunk.
  The SHA-256 of the chunk file is pinned in `configs/corpus_sha256.txt`.
- Evaluation questions: the same dataset's questions and reference answers. All reported numbers are in `results/`.

## Evaluation
See the README results block (generated from `results/`). Judge threshold and calibration come from the evaluation
repository (judge vs the dataset's LLM-jury labels on a held-out half of the questions); they are reused, not
re-tuned on the service's answers.

## Known failure modes
- Answers found only in tables or images are often missed (no OCR).
- The model can answer from a passage that is related but not the labelled source; citations show which passage
  was used, so a reader can check.
- Abstention depends on the instruction; the model sometimes writes 見つかりません inside a longer answer.
  The service counts an answer as abstained only when it starts with 見つかりません.

## Operational limits
Single process, single GPU (RTX 5060 Ti, 16 GB). Throughput and latency under load: README load-test table.
