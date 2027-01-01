# Stress certification harness

`benchmarks/stress_test.py` drives `POST /rag/retrieve` with concurrent in-process requests (ASGI transport) against a seeded in-memory corpus. It never calls an LLM, so results measure framework and retrieval overhead only. Network latency and provider latency are excluded.

## Run

```bash
# Reduced profile (what CI runs through tests/test_stress_certification.py)
python benchmarks/stress_test.py --requests 2000 --concurrency 50

# Full certification profile: 10,000 requests, 100 concurrent
python benchmarks/stress_test.py --requests 10000 --concurrency 100 --json-out stress.json
# or, through pytest
RAG_STRESS_FULL=1 pytest tests/test_stress_certification.py -k full
```

The script exits with status 1 when any request fails or when traced memory growth after warm-up exceeds `--max-memory-growth-mb` (default 10 MB).

## Reference run

Measured on the maintainer's Windows 11 workstation, Python 3.14, framework `0.27.1`, corpus of 500 documents, 500 warm-up requests excluded.

| Metric | Result | Target |
|---|---|---|
| Requests / concurrency | 10,000 / 100 | 10,000+ / 100+ |
| Errors | 0 | 0 |
| Memory growth (tracemalloc) | 6.7 MB | bounded (threshold 10 MB) |
| p50 / p95 / p99 latency | 20.5 / 28.5 / 37.4 ms | sub-millisecond retrieval |
| Throughput | 46 rps | not specified |

**Status:** the reliability and memory targets pass. The sub-millisecond latency target does not pass in this run. Latency here includes queueing on one event loop with 100 concurrent in-flight requests, plus the MockEmbeddingProvider and brute-force search over 500 documents. A certification claim for sub-millisecond latency needs a run on production-like hardware, with the real embedding provider and the deployed topology (Uvicorn workers behind a proxy).

Rerun the full profile on the target hardware before publishing numbers externally, and store the JSON output with the release.
