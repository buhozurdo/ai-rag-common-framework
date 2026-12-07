"""Comprehensive tests for RAG Triad Evaluation and Hallucination Detection (EPIC-06 / FEAT-09 / TASK-18)."""

import pytest

from common_framework.eval.hallucination import (
    HallucinationDetector,
    HallucinationReport,
)
from common_framework.eval.triad import (
    RAGTriadEvaluator,
    RAGTriadScore,
)
from common_framework.rag.models import Document


# ---------------------------------------------------------------------------
# Hallucination Detection Tests (TASK-18)
# ---------------------------------------------------------------------------


def test_hallucination_detector_grounded_answer():
    detector = HallucinationDetector()
    context = (
        "PostgreSQL is a powerful, open-source object-relational database system "
        "with over 35 years of active development. It uses SQL language combined with many features."
    )
    answer = (
        "PostgreSQL is an open-source object-relational database system. "
        "It features over 35 years of active development and uses the SQL language."
    )

    report: HallucinationReport = detector.detect(answer=answer, context=context)

    assert report.is_grounded is True
    assert report.overall_grounding_score >= 0.70
    assert len(report.unsupported_claims) == 0
    assert report.hallucination_rate == 0.0


def test_hallucination_detector_unsupported_claims():
    detector = HallucinationDetector()
    context = "The Apollo 11 mission landed astronauts on the Moon in July 1969."
    # Fabricated / hallucinated claim
    answer = (
        "The Apollo 11 mission landed astronauts on the Moon in July 1969. "
        "The spacecraft was piloted by Albert Einstein and landed on Mars in 1985."
    )

    report = detector.detect(answer=answer, context=context)

    assert report.is_grounded is False
    assert len(report.unsupported_claims) >= 1
    assert any("Mars" in c or "Einstein" in c for c in report.unsupported_claims)
    assert report.hallucination_rate > 0.0


def test_hallucination_detector_document_objects():
    detector = HallucinationDetector()
    docs = [
        Document(content="FastAPI is built on top of Starlette and Pydantic.", id="doc1"),
        Document(content="It provides native asynchronous support with high performance.", id="doc2"),
    ]
    answer = "FastAPI is built on Starlette and Pydantic with native asynchronous support."

    report = detector.detect(answer=answer, context=docs)
    assert report.is_grounded is True
    assert report.overall_grounding_score > 0.60


def test_hallucination_detector_empty_inputs():
    detector = HallucinationDetector()
    assert detector.detect(answer="", context="Some context").is_grounded is True
    assert detector.detect(answer="Some answer", context="").is_grounded is False


# ---------------------------------------------------------------------------
# RAG Triad Evaluation Tests (FEAT-09)
# ---------------------------------------------------------------------------


def test_rag_triad_evaluator_ideal_interaction():
    evaluator = RAGTriadEvaluator()
    query = "What framework is FastAPI built on top of?"
    context = "FastAPI is a modern web framework built on top of Starlette and Pydantic."
    answer = "FastAPI is built on top of Starlette and Pydantic."

    score: RAGTriadScore = evaluator.evaluate(query=query, context=context, answer=answer)

    assert score.passed is True
    assert score.context_relevance > 0.70
    assert score.groundedness > 0.70
    assert score.answer_relevance > 0.60
    assert score.composite_score >= 0.70
    assert score.details["is_grounded"] is True


def test_rag_triad_evaluator_irrelevant_context():
    evaluator = RAGTriadEvaluator()
    query = "How do I configure OAuth2 in FastAPI?"
    # Retrieved context is totally irrelevant (e.g. biology)
    context = "Photosynthesis is the process used by plants to convert light energy into chemical energy."
    answer = "OAuth2 is configured in FastAPI using security utilities."

    score = evaluator.evaluate(query=query, context=context, answer=answer)

    # Context relevance should be near 0
    assert score.context_relevance < 0.20
    # Because context didn't support the answer, groundedness fails
    assert score.groundedness < 0.40
    assert score.passed is False


def test_rag_triad_evaluator_irrelevant_answer():
    evaluator = RAGTriadEvaluator()
    query = "What is the capital of Canada?"
    context = "Ottawa is the capital city of Canada, located in Ontario."
    # Answer completely ignores the question
    answer = "The weather today in Tokyo is sunny and pleasant."

    score = evaluator.evaluate(query=query, context=context, answer=answer)

    assert score.answer_relevance < 0.15
    assert score.passed is False


def test_rag_triad_batch_evaluation():
    evaluator = RAGTriadEvaluator()
    records = [
        {
            "query": "Who created Python?",
            "context": "Python was created by Guido van Rossum and released in 1991.",
            "answer": "Guido van Rossum created Python in 1991.",
        },
        {
            "query": "What is Docker?",
            "context": "Docker is a platform for developing, shipping, and running applications in containers.",
            "answer": "Docker runs applications inside isolated containers.",
        },
        {
            "query": "Explain photosynthesis.",
            "context": "SQLite is a C-language library that implements a small, fast SQL database engine.",
            "answer": "Photosynthesis converts light into chemical sugar.",
        },
    ]

    batch_summary = evaluator.evaluate_batch(records)

    assert batch_summary["count"] == 3
    assert len(batch_summary["scores"]) == 3
    # 2 passed, 1 failed due to irrelevant context
    assert 0.60 <= batch_summary["pass_rate"] <= 0.70
    assert batch_summary["mean_composite_score"] > 0.50


# ---------------------------------------------------------------------------
# LLM-as-a-Judge Evaluation Tests (FEAT-52)
# ---------------------------------------------------------------------------


class _StubJudgeLLMClient:
    """Minimal stub implementing structured_complete for LLM-as-a-judge unit tests."""

    def __init__(self, handler):
        self._handler = handler
        self.calls: list[dict] = []

    async def structured_complete(self, messages, response_model, model=None, temperature=None, **kwargs):
        self.calls.append(
            {
                "messages": messages,
                "response_model": response_model,
                "model": model,
                "temperature": temperature,
                "kwargs": kwargs,
            }
        )
        return await self._handler(messages, response_model, model, temperature)


def test_rag_triad_mode_configuration_and_validation():
    from common_framework.eval import LLMJudgeVerdict

    default_eval = RAGTriadEvaluator()
    assert default_eval.resolved_mode == "heuristic"

    stub = _StubJudgeLLMClient(lambda *a: None)
    auto_judge = RAGTriadEvaluator(llm_client=stub)
    assert auto_judge.resolved_mode == "llm_judge"

    forced_heuristic = RAGTriadEvaluator(llm_client=stub, mode="heuristic")
    assert forced_heuristic.resolved_mode == "heuristic"

    with pytest.raises(ValueError, match="llm_client must be provided"):
        RAGTriadEvaluator(mode="llm_judge")

    with pytest.raises(ValueError, match="Unsupported evaluation mode"):
        RAGTriadEvaluator(mode="invalid_mode")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="weights must be a 3-tuple"):
        RAGTriadEvaluator(weights=(0.5, 0.5))  # type: ignore[arg-type]

    assert LLMJudgeVerdict.__name__ == "LLMJudgeVerdict"


async def test_rag_triad_llm_judge_semantic_paraphrase_and_prompt_details():
    from common_framework.eval import LLMJudgeVerdict

    async def _handler(messages, response_model, model, temperature):
        return LLMJudgeVerdict(
            context_relevance=0.95,
            context_relevance_reason="Context identifies France's seat of government.",
            groundedness=0.98,
            groundedness_reason="All claims are supported by the retrieved passage.",
            answer_relevance=0.92,
            answer_relevance_reason="Directly answers the user question.",
            unsupported_claims=[],
        )

    stub = _StubJudgeLLMClient(_handler)
    evaluator = RAGTriadEvaluator(
        llm_client=stub,
        judge_model="gpt-4o-mini",
        judge_temperature=0.1,
    )

    # Low lexical overlap ("seat of government" / "French Republic" vs "capital" / "France")
    score = await evaluator.evaluate_async(
        query="What is the capital of France?",
        context=[Document(content="Paris serves as the seat of government for the French Republic.", id="d1")],
        answer="The administrative center of the French Republic is Paris.",
    )

    assert len(stub.calls) == 1
    call = stub.calls[0]
    assert call["response_model"] is LLMJudgeVerdict
    assert call["model"] == "gpt-4o-mini"
    assert call["temperature"] == 0.1
    assert "What is the capital of France?" in call["messages"][1].content
    assert "French Republic" in call["messages"][1].content

    assert score.passed is True
    assert score.context_relevance == 0.95
    assert score.groundedness == 0.98
    assert score.answer_relevance == 0.92
    assert score.composite_score == round(0.30 * 0.95 + 0.40 * 0.98 + 0.30 * 0.92, 3)
    assert score.details["mode"] == "llm_judge"
    assert score.details["judge_model"] == "gpt-4o-mini"
    assert score.details["is_grounded"] is True
    assert score.details["unsupported_claims"] == []
    assert score.details["reasons"]["groundedness"] == "All claims are supported by the retrieved passage."


async def test_rag_triad_llm_judge_flags_unsupported_claims_and_empty_context():
    from common_framework.eval import LLMJudgeVerdict

    async def _handler(messages, response_model, model, temperature):
        assert "Retrieved Context:\n(empty)" in messages[1].content
        return LLMJudgeVerdict(
            context_relevance=0.0,
            groundedness=0.25,
            answer_relevance=0.9,
            unsupported_claims=["The service guarantees 99.999% uptime."],
        )

    stub = _StubJudgeLLMClient(_handler)
    evaluator = RAGTriadEvaluator(llm_client=stub, mode="llm_judge", pass_threshold=0.30)

    score = await evaluator.evaluate_async(
        query="What is the uptime SLA?",
        context="",
        answer="The service guarantees 99.999% uptime.",
    )

    # Even if composite >= pass_threshold (0.37 >= 0.30), unsupported claims fail grounding & pass check
    assert score.composite_score == 0.37
    assert score.details["is_grounded"] is False
    assert score.details["unsupported_claims"] == ["The service guarantees 99.999% uptime."]
    assert score.passed is False


async def test_rag_triad_llm_judge_checks_grounding_threshold_before_rounding():
    from common_framework.eval import LLMJudgeVerdict

    async def _handler(messages, response_model, model, temperature):
        return LLMJudgeVerdict(
            context_relevance=0.95,
            groundedness=0.5996,
            answer_relevance=0.95,
            unsupported_claims=[],
        )

    stub = _StubJudgeLLMClient(_handler)
    evaluator = RAGTriadEvaluator(llm_client=stub, pass_threshold=0.60)

    score = await evaluator.evaluate_async(
        query="What is the SLA?",
        context="Standard uptime is 99.9%.",
        answer="Standard uptime is 99.9%.",
    )

    assert score.groundedness == 0.6
    assert score.details["is_grounded"] is False
    assert score.passed is False


def test_rag_triad_llm_judge_sync_wrapper_outside_event_loop():
    from common_framework.eval import LLMJudgeVerdict

    async def _handler(messages, response_model, model, temperature):
        return LLMJudgeVerdict(
            context_relevance=0.8,
            groundedness=0.9,
            answer_relevance=0.85,
        )

    stub = _StubJudgeLLMClient(_handler)
    evaluator = RAGTriadEvaluator(llm_client=stub)

    score = evaluator.evaluate(
        query="How is auth handled?",
        context="Bearer JWT tokens are required on all endpoints.",
        answer="Endpoints require Bearer JWT tokens.",
    )

    assert score.passed is True
    assert score.details["mode"] == "llm_judge"


async def test_rag_triad_llm_judge_sync_wrapper_inside_running_event_loop():
    from common_framework.eval import LLMJudgeVerdict

    async def _handler(messages, response_model, model, temperature):
        return LLMJudgeVerdict(
            context_relevance=0.85,
            groundedness=0.9,
            answer_relevance=0.8,
        )

    stub = _StubJudgeLLMClient(_handler)
    evaluator = RAGTriadEvaluator(llm_client=stub)

    # Calling synchronous evaluate() from inside an active asyncio event loop must work via run_sync
    score = evaluator.evaluate(
        query="What database is used?",
        context="SQLite with FTS5 is used for embedded storage.",
        answer="Embedded storage uses SQLite with FTS5.",
    )
    assert score.passed is True
    assert score.details["mode"] == "llm_judge"


async def test_rag_triad_llm_judge_error_propagation_and_fallback():
    from common_framework.eval import LLMJudgeVerdict

    async def _failing_handler(messages, response_model, model, temperature):
        raise RuntimeError("Upstream judge model unavailable")

    stub = _StubJudgeLLMClient(_failing_handler)

    strict_eval = RAGTriadEvaluator(llm_client=stub, fallback_to_heuristic=False)
    with pytest.raises(RuntimeError, match="Upstream judge model unavailable"):
        await strict_eval.evaluate_async(
            query="What is Python?",
            context="Python is a programming language.",
            answer="Python is a programming language.",
        )

    fallback_eval = RAGTriadEvaluator(llm_client=stub, fallback_to_heuristic=True)
    score = await fallback_eval.evaluate_async(
        query="What is Python?",
        context="Python is a programming language.",
        answer="Python is a programming language.",
    )
    assert score.passed is True
    assert score.details["mode"] == "heuristic_fallback"
    assert "Upstream judge model unavailable" in score.details["judge_error"]
    assert LLMJudgeVerdict is not None


async def test_rag_triad_llm_judge_batch_async_and_concurrency():
    import asyncio
    from common_framework.eval import LLMJudgeVerdict

    active = 0
    max_seen = 0

    async def _handler(messages, response_model, model, temperature):
        nonlocal active, max_seen
        active += 1
        max_seen = max(max_seen, active)
        await asyncio.sleep(0.01)
        active -= 1
        prompt = messages[1].content
        if "fail" in prompt:
            return LLMJudgeVerdict(
                context_relevance=0.1,
                groundedness=0.2,
                answer_relevance=0.2,
                unsupported_claims=["Fabricated claim"],
            )
        return LLMJudgeVerdict(
            context_relevance=0.9,
            groundedness=0.95,
            answer_relevance=0.9,
        )

    stub = _StubJudgeLLMClient(_handler)
    evaluator = RAGTriadEvaluator(llm_client=stub)

    records = [
        {"query": f"Question {i}", "context": f"Context {i}", "answer": f"Answer {i}"}
        for i in range(4)
    ] + [{"query": "fail question", "context": "unrelated", "answer": "Fabricated claim"}]

    summary = await evaluator.evaluate_batch_async(records, max_concurrency=2)
    assert summary["count"] == 5
    assert summary["pass_rate"] == 0.8
    assert max_seen <= 2
    assert summary["scores"][-1].passed is False

    # Synchronous evaluate_batch in llm_judge mode
    sync_summary = evaluator.evaluate_batch(records[:2])
    assert sync_summary["count"] == 2
    assert sync_summary["pass_rate"] == 1.0

    # Async evaluate_async and evaluate_batch_async in heuristic mode
    heuristic_eval = RAGTriadEvaluator(mode="heuristic")
    h_score = await heuristic_eval.evaluate_async(
        query="What is Python?",
        context="Python is a programming language.",
        answer="Python is a programming language.",
    )
    assert h_score.details["mode"] == "heuristic"
    h_batch = await heuristic_eval.evaluate_batch_async(
        [{"query": "What is Python?", "context": "Python is a programming language.", "answer": "Python is a programming language."}]
    )
    assert h_batch["count"] == 1
    assert h_batch["pass_rate"] == 1.0

    empty_summary = await evaluator.evaluate_batch_async([])
    assert empty_summary["count"] == 0
    assert empty_summary["scores"] == []

    with pytest.raises(ValueError, match="max_concurrency must be >= 1"):
        await evaluator.evaluate_batch_async(records, max_concurrency=0)


def test_rag_triad_llm_judge_top_level_exports():
    from common_framework import LLMJudgeVerdict, RAGTriadEvaluator as TopEvaluator, RAGTriadScore as TopScore

    assert TopEvaluator is RAGTriadEvaluator
    assert TopScore is RAGTriadScore
    assert LLMJudgeVerdict.__name__ == "LLMJudgeVerdict"


async def test_rag_triad_batch_async_cancels_siblings_on_failure():
    import asyncio
    from common_framework.eval import LLMJudgeVerdict

    sibling_started = asyncio.Event()
    sibling_cancelled = False
    sibling_finished = False

    async def _handler(messages, response_model, model, temperature):
        nonlocal sibling_cancelled, sibling_finished
        prompt = messages[1].content
        if "boom" in prompt:
            await sibling_started.wait()
            raise RuntimeError("Judge call failed")
        sibling_started.set()
        try:
            await asyncio.sleep(5)
            return LLMJudgeVerdict(context_relevance=1.0, groundedness=1.0, answer_relevance=1.0)
        except asyncio.CancelledError:
            sibling_cancelled = True
            raise
        finally:
            sibling_finished = True

    stub = _StubJudgeLLMClient(_handler)
    evaluator = RAGTriadEvaluator(llm_client=stub)

    records = [
        {"query": "slow sibling", "context": "ctx", "answer": "ans"},
        {"query": "boom", "context": "ctx", "answer": "ans"},
    ]

    with pytest.raises(RuntimeError, match="Judge call failed"):
        await evaluator.evaluate_batch_async(records, max_concurrency=2)

    assert sibling_cancelled is True
    assert sibling_finished is True


async def test_rag_triad_async_heuristic_paths_offload_to_thread():
    import threading

    loop_thread_id = threading.get_ident()
    observed_threads: list[int] = []

    evaluator = RAGTriadEvaluator(mode="heuristic")
    original = evaluator._evaluate_heuristic

    def _wrapped_heuristic(*args, **kwargs):
        observed_threads.append(threading.get_ident())
        return original(*args, **kwargs)

    evaluator._evaluate_heuristic = _wrapped_heuristic  # type: ignore[method-assign]

    await evaluator.evaluate_async(
        query="What is Python?",
        context="Python is a programming language.",
        answer="Python is a programming language.",
    )
    await evaluator.evaluate_batch_async(
        [{"query": "What is Python?", "context": "Python is a programming language.", "answer": "Python is a programming language."}]
    )

    async def _failing_handler(messages, response_model, model, temperature):
        raise RuntimeError("boom")

    fallback_eval = RAGTriadEvaluator(
        llm_client=_StubJudgeLLMClient(_failing_handler),
        fallback_to_heuristic=True,
    )
    orig_fb = fallback_eval._evaluate_heuristic

    def _wrapped_fb(*args, **kwargs):
        observed_threads.append(threading.get_ident())
        return orig_fb(*args, **kwargs)

    fallback_eval._evaluate_heuristic = _wrapped_fb  # type: ignore[method-assign]
    await fallback_eval.evaluate_async(
        query="What is Python?",
        context="Python is a programming language.",
        answer="Python is a programming language.",
    )

    assert len(observed_threads) == 3
    assert all(tid != loop_thread_id for tid in observed_threads)
