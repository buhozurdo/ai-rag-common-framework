"""Reduced stress run executed in CI; the full certification run is opt-in.

Set ``RAG_STRESS_FULL=1`` to run the 10,000-request, 100-concurrency profile.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))

import stress_test  # noqa: E402


@pytest.mark.asyncio
async def test_reduced_stress_run_has_no_errors_and_bounded_memory():
    result = await stress_test.run_stress(
        total_requests=400,
        concurrency=20,
        n_docs=100,
        warmup_requests=50,
        max_memory_growth_mb=10.0,
    )
    assert result.errors == 0
    assert result.requests == 400
    assert result.p50_ms <= result.p99_ms
    assert result.memory_growth_mb <= result.max_memory_growth_mb
    assert result.passed


@pytest.mark.asyncio
@pytest.mark.skipif(os.getenv("RAG_STRESS_FULL") != "1", reason="set RAG_STRESS_FULL=1 for the full profile")
async def test_full_certification_profile():
    result = await stress_test.run_stress(total_requests=10_000, concurrency=100, n_docs=500)
    assert result.errors == 0
    assert result.passed
