"""Concurrency and memory stress harness for the RAG HTTP API.

Drives ``POST /rag/retrieve`` through an in-process ASGI transport (no network
hop), so the numbers reflect framework and retrieval overhead, not your
network or LLM provider. The LLM is never called.

Usage::

    python benchmarks/stress_test.py                      # 10,000 requests, 100 concurrent
    python benchmarks/stress_test.py --requests 2000 --concurrency 50
    python benchmarks/stress_test.py --json-out results.json

The process exits with status 1 when any request fails or when memory
growth after warm-up exceeds ``--max-memory-growth-mb``.
"""

from __future__ import annotations

import argparse
import asyncio
import gc
import json
import random
import statistics
import sys
import time
import tracemalloc
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Optional

import httpx

from common_framework.api import create_app
from common_framework.core.llm import BaseLLMClient, ChatMessage, ChatResponse, TokenUsage
from common_framework.rag.embeddings import MockEmbeddingProvider
from common_framework.rag.engine import RAGEngine
from common_framework.rag.vectorstore import InMemoryVectorStore

WORDS = (
    "framework retrieval vector embedding chunk pipeline agent tool memory "
    "guardrail budget cache security tenant audit metrics index query rerank"
).split()


class NoLLM(BaseLLMClient):
    """Retrieval-only benchmark: the LLM must never be reached."""

    async def complete(self, messages: list[ChatMessage], model: Optional[str] = None, temperature: float = 0.0,
                       max_tokens: Optional[int] = None, **kwargs: Any) -> ChatResponse:  # pragma: no cover
        raise RuntimeError("stress harness must not call the LLM")

    async def structured_complete(self, response_model: type[Any], messages: list[ChatMessage],
                                  model: Optional[str] = None, temperature: float = 0.0, **kwargs: Any) -> Any:
        raise RuntimeError("stress harness must not call the LLM")  # pragma: no cover


def build_corpus(rng: random.Random, n_docs: int) -> list[str]:
    return [" ".join(rng.choice(WORDS) for _ in range(rng.randint(30, 80))) for _ in range(n_docs)]


def build_app(n_docs: int, seed: int = 1234):
    rng = random.Random(seed)
    engine = RAGEngine(
        vector_store=InMemoryVectorStore(),
        embedding_provider=MockEmbeddingProvider(dimension=64),
        llm_client=NoLLM(),
    )
    return create_app(enable_rag_routes=True, rag_engine=engine, enable_metrics=False), engine, rng


async def seed_corpus(engine: RAGEngine, texts: list[str]) -> None:
    await engine.ingest_texts(texts, collection="stress")


@dataclass
class StressResult:
    requests: int
    concurrency: int
    errors: int
    duration_s: float
    throughput_rps: float
    p50_ms: float
    p95_ms: float
    p99_ms: float
    max_ms: float
    memory_growth_mb: float
    max_memory_growth_mb: float
    passed: bool


def _percentile(sorted_values: list[float], pct: float) -> float:
    if not sorted_values:
        return 0.0
    idx = min(len(sorted_values) - 1, max(0, round(pct / 100 * len(sorted_values)) - 1))
    return sorted_values[idx]


async def run_stress(
    total_requests: int = 10_000,
    concurrency: int = 100,
    n_docs: int = 500,
    warmup_requests: int = 500,
    max_memory_growth_mb: float = 10.0,
    seed: int = 1234,
) -> StressResult:
    app, engine, rng = build_app(n_docs, seed)
    await seed_corpus(engine, build_corpus(rng, n_docs))
    transport = httpx.ASGITransport(app=app)
    payloads = [
        {"query": " ".join(rng.choice(WORDS) for _ in range(4)), "collection": "stress", "top_k": 4}
        for _ in range(256)
    ]
    latencies: list[float] = []
    errors = 0
    sem = asyncio.Semaphore(concurrency)

    async with httpx.AsyncClient(transport=transport, base_url="http://stress.local") as client:

        async def one(i: int) -> None:
            nonlocal errors
            async with sem:
                start = time.perf_counter()
                try:
                    resp = await client.post("/rag/retrieve", json=payloads[i % len(payloads)])
                    ok = resp.status_code == 200
                except Exception:
                    ok = False
                elapsed_ms = (time.perf_counter() - start) * 1000
                latencies.append(elapsed_ms)
                if not ok:
                    errors += 1

        # Warm up caches, lazy imports and connection state before measuring memory.
        await asyncio.gather(*(one(i) for i in range(warmup_requests)))
        latencies.clear()
        errors = 0
        gc.collect()
        tracemalloc.start()
        baseline, _ = tracemalloc.get_traced_memory()

        started = time.perf_counter()
        await asyncio.gather(*(one(i) for i in range(total_requests)))
        duration = time.perf_counter() - started

        gc.collect()
        current, _ = tracemalloc.get_traced_memory()
        tracemalloc.stop()

    growth_mb = (current - baseline) / (1024 * 1024)
    ordered = sorted(latencies)
    passed = errors == 0 and growth_mb <= max_memory_growth_mb
    return StressResult(
        requests=total_requests,
        concurrency=concurrency,
        errors=errors,
        duration_s=round(duration, 3),
        throughput_rps=round(total_requests / duration, 1) if duration else 0.0,
        p50_ms=round(_percentile(ordered, 50), 3),
        p95_ms=round(_percentile(ordered, 95), 3),
        p99_ms=round(_percentile(ordered, 99), 3),
        max_ms=round(ordered[-1], 3) if ordered else 0.0,
        memory_growth_mb=round(growth_mb, 3),
        max_memory_growth_mb=max_memory_growth_mb,
        passed=passed,
    )


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--requests", type=int, default=10_000)
    p.add_argument("--concurrency", type=int, default=100)
    p.add_argument("--docs", type=int, default=500, help="Documents in the seeded corpus")
    p.add_argument("--warmup", type=int, default=500)
    p.add_argument("--max-memory-growth-mb", type=float, default=10.0)
    p.add_argument("--json-out", type=Path, default=None)
    return p


def main(argv: Optional[list[str]] = None) -> int:
    args = _parser().parse_args(argv)
    result = asyncio.run(
        run_stress(
            total_requests=args.requests,
            concurrency=args.concurrency,
            n_docs=args.docs,
            warmup_requests=args.warmup,
            max_memory_growth_mb=args.max_memory_growth_mb,
        )
    )
    report = asdict(result)
    print(json.dumps(report, indent=2))
    if args.json_out:
        args.json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if not result.passed:
        print("FAILED: errors or memory growth above threshold", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
