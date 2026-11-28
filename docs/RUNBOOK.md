# Runbook

## Start
Native (GPU, the evaluated set-up):
```bash
JARAG_INDEX_DIR=index/current uvicorn jarag.app:app_factory --factory --host 127.0.0.1 --port 8000
curl -s localhost:8000/ready          # 200 when the index and models are loaded (see the note below)
```
Container, CPU smoke image (BM25 + small model, answer quality not evaluated):
```bash
podman build --format docker -f Containerfile.cpu -t localhost/ja-rag-service:cpu .
mkdir -p hf-cache    # model downloads; the container user (uid 10001) is mapped to you by --userns
podman run --rm --userns=keep-id:uid=10001,gid=10001 -p 127.0.0.1:8001:8000 \
  -v ./index:/srv/index:ro -v ./hf-cache:/srv/hf localhost/ja-rag-service:cpu
```
Container, GPU image (needs the NVIDIA container toolkit and a CDI spec on the host):
```bash
podman build --format docker -f Containerfile -t localhost/ja-rag-service:gpu .
podman run --rm --device nvidia.com/gpu=all --userns=keep-id:uid=10001,gid=10001 -p 127.0.0.1:8000:8000 \
  -v ./index:/srv/index:ro -v ./hf-cache:/srv/hf localhost/ja-rag-service:gpu
```

## Stop
Ctrl-C (native), or `podman stop <container>`. In-flight requests in a generate batch finish first only if the
process gets time to drain; a hard kill drops them (clients get a connection error and should retry).

## Configuration
Environment variables with the prefix `JARAG_` (see `src/jarag/config.py`): `INDEX_DIR`, `RETRIEVAL`
(`hybrid` or `bm25`), `DEVICE`, `GENERATOR_MODEL`, `MAX_NEW_TOKENS`, `CONTEXT_CHUNKS`, `BATCH_MAX_SIZE`,
`BATCH_MAX_WAIT_MS`, `MAX_QUESTION_CHARS`, `LOG_LEVEL`.

## Index versions and roll back
- Build: `python scripts/build_index.py --activate` writes `index/<version>/` (chunks, embeddings, manifest with
  SHA-256 of every file) and points `index/current` at it. The version name contains a hash of the files, so an
  identical rebuild gives the same version. Each build is a run in MLflow (`mlflow ui --backend-store-uri
  sqlite:///mlflow.db`, experiment `index-builds`).
- Roll back without rebuilding: `python scripts/build_index.py --activate-version <older version>`, then restart.
  The script refuses a version whose checksums do not match.
- The service refuses to start if any checksum in the manifest fails (`IndexIntegrityError` in the log).

## Metrics (`GET /metrics`, Prometheus text)
| Metric | Meaning |
|---|---|
| `jarag_requests_total{endpoint,status}` | every `/ask` response by status, counted in middleware (200; 422 bad input, from validation or the length check; 500 any server error; 503 not ready) |
| `jarag_stage_seconds{stage}` | latency histograms: `retrieval`, `generate_batch`, `total` |
| `jarag_batch_size` | requests per generate call (micro-batching at work when > 1) |
| `jarag_abstentions_total` | answers that said 見つかりません |
| `jarag_index_info{version,retrieval}` | which index version is loaded |

A rising abstention share after an index change is the first sign that retrieval got worse: run
`python scripts/regression_eval.py --mode hybrid` against the new index before switching.

## Logs
One JSON line per request (`request_id`, `abstained`, `n_cited`, `retrieval_ms`, `generation_ms`). Send an
`x-request-id` header to trace a request; otherwise the service makes one.

## Common failures
| Symptom | Likely cause | Fix |
|---|---|---|
| connection refused on `/health` and `/ready` | the models and index load before the server opens its port | wait; check the log for the `ready` line |
| `/ready` returns 503 after it was up | the generation batcher stopped (logged as `batcher_died`), or the service is shutting down | restart the service; the log line has the error |
| `IndexIntegrityError` at start | index files changed or incomplete copy | rebuild, or activate the previous version |
| CUDA out of memory | another GPU job running | one GPU job at a time; lower `JARAG_BATCH_MAX_SIZE` |
| p95 latency grows with load | requests queue behind long generations | lower `JARAG_MAX_NEW_TOKENS` or add replicas |
