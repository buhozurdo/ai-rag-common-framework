"""Lightweight RAG Triad Evaluation Suite (FEAT-09 / FEAT-52)."""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Literal, Optional, Sequence
from pydantic import BaseModel, Field

from common_framework.core._async import run_sync
from common_framework.core.llm import BaseLLMClient, ChatMessage, Role
from common_framework.eval.hallucination import HallucinationDetector, _STOP_WORDS
from common_framework.rag.bm25 import tokenize
from common_framework.rag.models import Document

logger = logging.getLogger("common_framework.eval.triad")

EvaluationMode = Literal["auto", "heuristic", "llm_judge"]
ContextInput = str | Sequence[str] | Sequence[Document]

_JUDGE_SYSTEM_PROMPT = """You are an impartial, strict RAG evaluation judge.
Score the interaction across three independent dimensions on a 0.0 to 1.0 scale:
1. context_relevance: How relevant and useful is the retrieved context for answering the user query?
   - 1.0: Context directly contains the information needed to answer the query.
   - 0.0: Context is completely unrelated or empty.
2. groundedness: Is every factual claim in the answer strictly supported by the retrieved context?
   - 1.0: All claims are faithfully supported by the context with zero hallucinations.
   - 0.0: The answer fabricates facts, contradicts the context, or has no supporting context.
   - List every unsupported or fabricated claim in unsupported_claims (empty list if fully grounded).
3. answer_relevance: How directly, accurately, and completely does the answer address the user query?
   - 1.0: Directly answers the query without evading or going off-topic.
   - 0.0: Completely ignores or fails to address the query.

Be objective and concise in each justification."""


class LLMJudgeVerdict(BaseModel):
    """Structured LLM-as-a-judge evaluation scores and rationales for the RAG Triad."""

    context_relevance: float = Field(
        ge=0.0,
        le=1.0,
        description="Score from 0.0 to 1.0 measuring retrieved context relevance to the query",
    )
    context_relevance_reason: str = Field(
        default="",
        description="Concise justification for the context_relevance score",
    )
    groundedness: float = Field(
        ge=0.0,
        le=1.0,
        description="Score from 0.0 to 1.0 measuring whether answer claims are faithfully supported by context",
    )
    groundedness_reason: str = Field(
        default="",
        description="Concise justification for the groundedness score",
    )
    answer_relevance: float = Field(
        ge=0.0,
        le=1.0,
        description="Score from 0.0 to 1.0 measuring how directly the answer addresses the query",
    )
    answer_relevance_reason: str = Field(
        default="",
        description="Concise justification for the answer_relevance score",
    )
    unsupported_claims: list[str] = Field(
        default_factory=list,
        description="Specific claims in the answer that lack support in the retrieved context",
    )


class RAGTriadScore(BaseModel):
    """Evaluation result assessing Context Relevance, Groundedness, and Answer Relevance."""

    context_relevance: float = Field(ge=0.0, le=1.0, description="How relevant retrieved context is to the query")
    groundedness: float = Field(ge=0.0, le=1.0, description="How faithfully the answer is supported by context")
    answer_relevance: float = Field(ge=0.0, le=1.0, description="How directly the answer answers the user query")
    composite_score: float = Field(ge=0.0, le=1.0, description="Weighted aggregate quality score")
    passed: bool = Field(description="Whether composite score meets the passing threshold")
    details: dict[str, Any] = Field(default_factory=dict)


class RAGTriadEvaluator:
    """Evaluation engine assessing RAG quality via zero-dependency heuristics or LLM-as-a-judge."""

    def __init__(
        self,
        hallucination_detector: Optional[HallucinationDetector] = None,
        pass_threshold: float = 0.60,
        weights: Optional[tuple[float, float, float]] = None,
        stopwords: Optional[set[str]] = None,
        llm_client: Optional[BaseLLMClient] = None,
        mode: EvaluationMode = "auto",
        judge_model: Optional[str] = None,
        judge_temperature: float = 0.0,
        fallback_to_heuristic: bool = False,
    ) -> None:
        if mode not in ("auto", "heuristic", "llm_judge"):
            raise ValueError(f"Unsupported evaluation mode: {mode!r}. Expected 'auto', 'heuristic', or 'llm_judge'.")
        if mode == "llm_judge" and llm_client is None:
            raise ValueError("llm_client must be provided when mode='llm_judge'.")
        if weights is not None and len(weights) != 3:
            raise ValueError("weights must be a 3-tuple of (context_relevance, groundedness, answer_relevance).")

        self.detector = hallucination_detector or HallucinationDetector(stopwords=stopwords)
        self.pass_threshold = pass_threshold
        # Weights for (context_relevance, groundedness, answer_relevance)
        self.weights = weights or (0.30, 0.40, 0.30)
        self.stopwords = set(stopwords) if stopwords is not None else getattr(self.detector, "stopwords", set(_STOP_WORDS))
        self.llm_client = llm_client
        self.mode: EvaluationMode = mode
        self.judge_model = judge_model
        self.judge_temperature = judge_temperature
        self.fallback_to_heuristic = fallback_to_heuristic

    @property
    def resolved_mode(self) -> Literal["heuristic", "llm_judge"]:
        """Return the effective evaluation mode after resolving 'auto'."""
        if self.mode == "llm_judge" or (self.mode == "auto" and self.llm_client is not None):
            return "llm_judge"
        return "heuristic"

    def _extract_context_text(
        self,
        context: ContextInput,
    ) -> str:
        if isinstance(context, str):
            return context
        texts: list[str] = []
        for item in context:
            if isinstance(item, Document):
                texts.append(item.content)
            elif isinstance(item, str):
                texts.append(item)
        return " ".join(texts)

    def _calculate_context_relevance(self, query: str, context_text: str) -> float:
        """Evaluate content term coverage of query terms in the retrieved context."""
        all_q_tokens = tokenize(query.lower())
        if not all_q_tokens or not context_text:
            return 0.0

        content_q = [t for t in all_q_tokens if t not in self.stopwords]
        active_q = content_q if content_q else all_q_tokens

        ctx_lower = context_text.lower()
        ctx_tokens = set(tokenize(ctx_lower))

        matched = [t for t in active_q if t in ctx_tokens]
        token_coverage = len(matched) / len(active_q)

        phrase_bonus = 0.0
        if len(query.strip()) > 10 and query.lower().strip() in ctx_lower:
            phrase_bonus = 0.25

        return min(1.0, round(token_coverage + phrase_bonus, 3))

    def _calculate_answer_relevance(self, query: str, answer: str) -> float:
        """Evaluate whether the answer directly aligns with the query keywords and intent."""
        all_q = tokenize(query.lower())
        all_a = tokenize(answer.lower())

        if not all_q or not all_a:
            return 0.0

        content_q = set(t for t in all_q if t not in self.stopwords)
        content_a = set(t for t in all_a if t not in self.stopwords)

        active_q = content_q if content_q else set(all_q)
        active_a = content_a if content_a else set(all_a)

        overlap = active_q.intersection(active_a)
        score = len(overlap) / len(active_q)

        # Penalize extremely terse answers (<3 words) for detailed questions
        if len(answer.split()) < 3 and len(query.split()) > 4:
            score *= 0.5

        return min(1.0, round(score, 3))

    def _compute_composite(
        self,
        context_rel: float,
        groundedness: float,
        answer_rel: float,
    ) -> float:
        w_ctx, w_grnd, w_ans = self.weights
        composite = (w_ctx * context_rel) + (w_grnd * groundedness) + (w_ans * answer_rel)
        return min(1.0, max(0.0, round(composite, 3)))

    def _evaluate_heuristic(
        self,
        query: str,
        context: ContextInput,
        answer: str,
    ) -> RAGTriadScore:
        """Evaluate RAG Triad metrics using deterministic lexical heuristics."""
        ctx_text = self._extract_context_text(context)

        context_rel = self._calculate_context_relevance(query, ctx_text)
        report = self.detector.detect(answer=answer, context=ctx_text)
        groundedness = report.overall_grounding_score
        answer_rel = self._calculate_answer_relevance(query, answer)
        composite = self._compute_composite(context_rel, groundedness, answer_rel)

        passed = composite >= self.pass_threshold and report.is_grounded

        return RAGTriadScore(
            context_relevance=context_rel,
            groundedness=groundedness,
            answer_relevance=answer_rel,
            composite_score=composite,
            passed=passed,
            details={
                "mode": "heuristic",
                "unsupported_claims": report.unsupported_claims,
                "hallucination_rate": report.hallucination_rate,
                "is_grounded": report.is_grounded,
            },
        )

    def _build_judge_messages(
        self,
        query: str,
        context_text: str,
        answer: str,
    ) -> list[ChatMessage]:
        rendered_context = context_text.strip() if context_text.strip() else "(empty)"
        user_prompt = (
            f"Query:\n{query}\n\n"
            f"Retrieved Context:\n{rendered_context}\n\n"
            f"Generated Answer:\n{answer}"
        )
        return [
            ChatMessage(role=Role.SYSTEM, content=_JUDGE_SYSTEM_PROMPT),
            ChatMessage(role=Role.USER, content=user_prompt),
        ]

    async def _evaluate_llm_judge(
        self,
        query: str,
        context: ContextInput,
        answer: str,
    ) -> RAGTriadScore:
        """Evaluate RAG Triad metrics using an LLM judge via structured_complete."""
        if self.llm_client is None:
            raise ValueError("llm_client must be provided when mode='llm_judge'.")

        ctx_text = self._extract_context_text(context)
        messages = self._build_judge_messages(query, ctx_text, answer)

        try:
            verdict: LLMJudgeVerdict = await self.llm_client.structured_complete(
                messages=messages,
                response_model=LLMJudgeVerdict,
                model=self.judge_model,
                temperature=self.judge_temperature,
            )
        except Exception as exc:
            if not self.fallback_to_heuristic:
                raise
            logger.warning("LLM judge evaluation failed (%s); falling back to heuristic mode.", exc)
            fallback_score = await asyncio.to_thread(
                self._evaluate_heuristic,
                query=query,
                context=context,
                answer=answer,
            )
            fallback_score.details["mode"] = "heuristic_fallback"
            fallback_score.details["judge_error"] = str(exc)
            return fallback_score

        context_rel = round(verdict.context_relevance, 3)
        groundedness = round(verdict.groundedness, 3)
        answer_rel = round(verdict.answer_relevance, 3)
        composite = self._compute_composite(context_rel, groundedness, answer_rel)

        is_grounded = (
            verdict.groundedness >= self.detector.min_overall_grounding
            and len(verdict.unsupported_claims) == 0
        )
        passed = composite >= self.pass_threshold and is_grounded

        return RAGTriadScore(
            context_relevance=context_rel,
            groundedness=groundedness,
            answer_relevance=answer_rel,
            composite_score=composite,
            passed=passed,
            details={
                "mode": "llm_judge",
                "judge_model": self.judge_model,
                "unsupported_claims": list(verdict.unsupported_claims),
                "is_grounded": is_grounded,
                "reasons": {
                    "context_relevance": verdict.context_relevance_reason,
                    "groundedness": verdict.groundedness_reason,
                    "answer_relevance": verdict.answer_relevance_reason,
                },
            },
        )

    async def evaluate_async(
        self,
        query: str,
        context: ContextInput,
        answer: str,
    ) -> RAGTriadScore:
        """Asynchronously run the RAG Triad assessment using the configured evaluation mode."""
        if self.resolved_mode == "llm_judge":
            return await self._evaluate_llm_judge(query=query, context=context, answer=answer)
        return await asyncio.to_thread(self._evaluate_heuristic, query=query, context=context, answer=answer)

    def evaluate(
        self,
        query: str,
        context: ContextInput,
        answer: str,
    ) -> RAGTriadScore:
        """Run the complete RAG Triad assessment on a single generation interaction.

        Note: In ``llm_judge`` mode, this synchronous wrapper invokes ``run_sync``,
        which creates or uses a separate event loop. Caller-managed ``httpx.AsyncClient``
        instances injected into ``llm_client`` must not be reused across event loops;
        omit ``client=`` to use a loop-scoped internal client or call ``evaluate_async()``.
        """
        if self.resolved_mode == "llm_judge":
            return run_sync(self._evaluate_llm_judge(query=query, context=context, answer=answer))
        return self._evaluate_heuristic(query=query, context=context, answer=answer)

    @staticmethod
    def _summarize_batch(scores: list[RAGTriadScore]) -> dict[str, Any]:
        """Compute aggregate benchmark metrics across evaluated RAGTriadScore entries."""
        if not scores:
            return {
                "count": 0,
                "pass_rate": 0.0,
                "mean_context_relevance": 0.0,
                "mean_groundedness": 0.0,
                "mean_answer_relevance": 0.0,
                "mean_composite_score": 0.0,
                "scores": [],
            }

        n = len(scores)
        passed_count = sum(1 for s in scores if s.passed)

        return {
            "count": n,
            "pass_rate": round(passed_count / n, 3),
            "mean_context_relevance": round(sum(s.context_relevance for s in scores) / n, 3),
            "mean_groundedness": round(sum(s.groundedness for s in scores) / n, 3),
            "mean_answer_relevance": round(sum(s.answer_relevance for s in scores) / n, 3),
            "mean_composite_score": round(sum(s.composite_score for s in scores) / n, 3),
            "scores": scores,
        }

    async def evaluate_batch_async(
        self,
        records: list[dict[str, Any]],
        max_concurrency: int = 5,
    ) -> dict[str, Any]:
        """Asynchronously evaluate a batch of records with bounded concurrency."""
        if max_concurrency < 1:
            raise ValueError(f"max_concurrency must be >= 1, got {max_concurrency}")
        if not records:
            return self._summarize_batch([])

        semaphore = asyncio.Semaphore(max_concurrency)

        async def _eval_one(rec: dict[str, Any]) -> RAGTriadScore:
            async with semaphore:
                return await self.evaluate_async(
                    query=rec["query"],
                    context=rec.get("context", ""),
                    answer=rec["answer"],
                )

        tasks = [asyncio.create_task(_eval_one(rec)) for rec in records]
        try:
            scores = list(await asyncio.gather(*tasks))
        except BaseException:
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            raise
        return self._summarize_batch(scores)

    def evaluate_batch(
        self,
        records: list[dict[str, Any]],
        max_concurrency: int = 5,
    ) -> dict[str, Any]:
        """Evaluate a batch of evaluation records and produce aggregate benchmark metrics.

        Note: In ``llm_judge`` mode, this synchronous wrapper invokes ``run_sync``.
        Caller-managed ``httpx.AsyncClient`` instances injected into ``llm_client`` must
        not be reused across event loops; omit ``client=`` to use a loop-scoped internal
        client or call ``evaluate_batch_async()`` on the client's event loop.
        """
        if self.resolved_mode == "llm_judge":
            return run_sync(self.evaluate_batch_async(records, max_concurrency=max_concurrency))

        scores = [
            self._evaluate_heuristic(
                query=rec["query"],
                context=rec.get("context", ""),
                answer=rec["answer"],
            )
            for rec in records
        ]
        return self._summarize_batch(scores)
