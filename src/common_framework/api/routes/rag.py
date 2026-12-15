"""FastAPI router providing standard endpoints for RAG ingestion, retrieval, and query synthesis."""

from __future__ import annotations

import hashlib
import hmac
import inspect
import json
import logging
import math
from typing import Any, AsyncIterator, Callable, Literal, Optional, Sequence
from fastapi import APIRouter, Depends, Header, HTTPException, Path as FastAPIPath, Request, Response, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, field_validator, model_validator

from common_framework.api.middleware.security import SlidingWindowRateLimiter
from common_framework.rag.engine import RAGEngine

logger = logging.getLogger("common_framework.api.rag")


# ---------------------------------------------------------------------------
# Request & Response Models
# ---------------------------------------------------------------------------


class RAGQueryRequest(BaseModel):
    """Payload for full RAG retrieval and synthesis."""

    query: str = Field(..., min_length=1, max_length=10_000, description="User question or query string")
    collection: str = Field(default="default", max_length=128, description="Target collection/namespace name")
    top_k: int = Field(default=4, ge=1, le=100, description="Number of context chunks to retrieve")
    mode: Literal["hybrid", "dense"] = Field(
        default="hybrid", description="Search mode: 'hybrid' (vector + BM25) or 'dense' (vector only)"
    )
    filter_metadata: Optional[dict[str, Any]] = Field(
        default=None, description="Key-value filters that document metadata must match"
    )
    system_prompt: Optional[str] = Field(
        default=None, max_length=10_000, description="Optional custom system prompt instructing the LLM synthesis"
    )
    model: Optional[str] = Field(
        default=None, max_length=128, description="Optional LLM model override"
    )
    temperature: Optional[float] = Field(
        default=None, ge=0.0, le=2.0, description="Sampling temperature for synthesis"
    )


class RAGRetrieveRequest(BaseModel):
    """Payload for retrieving document chunks without LLM synthesis."""

    query: str = Field(..., min_length=1, max_length=10_000, description="Search query string")
    collection: str = Field(default="default", max_length=128, description="Target collection/namespace name")
    top_k: int = Field(default=4, ge=1, le=100, description="Number of results to retrieve")
    mode: Literal["hybrid", "dense"] = Field(
        default="hybrid", description="Search mode: 'hybrid' (vector + BM25) or 'dense' (vector only)"
    )
    filter_metadata: Optional[dict[str, Any]] = Field(
        default=None, description="Key-value filters that document metadata must match"
    )


class RAGIngestRequest(BaseModel):
    """Payload for ingesting raw text strings into a collection."""

    texts: list[str] = Field(..., min_length=1, max_length=1_000, description="List of text chunks to embed and store")
    collection: str = Field(default="default", max_length=128, description="Target collection/namespace name")
    metadatas: Optional[list[dict[str, Any]]] = Field(
        default=None, max_length=1_000, description="Optional list of metadata dicts corresponding to texts"
    )

    @field_validator("texts")
    @classmethod
    def validate_texts(cls, v: list[str]) -> list[str]:
        total_chars = 0
        for idx, text in enumerate(v):
            if not text or not text.strip():
                raise ValueError(f"Text chunk at index {idx} cannot be empty.")
            if len(text) > 100_000:
                raise ValueError(f"Text chunk at index {idx} exceeds maximum allowed length of 100,000 characters.")
            total_chars += len(text)
        if total_chars > 10_000_000:
            raise ValueError("Total payload text exceeds maximum allowed size of 10,000,000 characters.")
        return v

    @model_validator(mode="after")
    def validate_metadatas_length(self) -> RAGIngestRequest:
        if self.metadatas is not None and len(self.metadatas) != len(self.texts):
            raise ValueError(
                f"Length of metadatas ({len(self.metadatas)}) must match length of texts ({len(self.texts)})."
            )
        return self


class RAGSearchResultItem(BaseModel):
    """Individual retrieved search chunk item."""

    id: str = Field(..., description="Document or chunk unique identifier")
    content: str = Field(..., description="Text content of the retrieved chunk")
    metadata: dict[str, Any] = Field(default_factory=dict, description="Metadata key-values")
    score: float = Field(..., description="Relevance score (higher is more relevant)")


class RAGRetrieveResponse(BaseModel):
    """Response payload for document retrieval."""

    query: str
    collection: str
    results: list[RAGSearchResultItem]
    count: int


class RAGQueryResponse(BaseModel):
    """Response payload for RAG synthesis."""

    answer: str
    sources: list[RAGSearchResultItem]
    model: Optional[str] = None
    tokens_used: Optional[int] = None


class RAGIngestResponse(BaseModel):
    """Response payload for document ingestion."""

    document_ids: list[str]
    count: int
    collection: str


class RAGCollectionsResponse(BaseModel):
    """List of all collections in the vector store."""

    collections: list[str]
    count: int


class RAGCollectionDeleteResponse(BaseModel):
    """Response payload after dropping a collection."""

    collection: str
    deleted: bool


# ---------------------------------------------------------------------------
# Router Factory
# ---------------------------------------------------------------------------


def create_rag_router(
    engine: Optional[RAGEngine] = None,
    prefix: str = "/rag",
    tags: Optional[Sequence[str]] = None,
    dependencies: Optional[Sequence[Any]] = None,
    api_key: Optional[str] = None,
    rate_limit_requests: Optional[int] = None,
    rate_limit_window_seconds: float = 60.0,
    rate_limit_key_func: Optional[Callable[[Request], str]] = None,
) -> APIRouter:
    """Build and return a FastAPI APIRouter configured with standard RAG endpoints.

    If an `engine` is passed, it is used directly. Otherwise, the router dynamically checks
    `request.app.state.rag_engine`, or lazily creates a default RAGEngine.
    If `api_key` is provided, requests must supply a matching Bearer or X-API-Key token.
    When `rate_limit_requests` is set, `/query` and `/ingest` use an in-process
    sliding window scoped by the configured API key (or client IP without one).
    Supply `rate_limit_key_func` to resolve a trusted authenticated tenant identity;
    do not base it on an unvalidated caller-controlled header.
    """
    if rate_limit_requests is not None and rate_limit_requests < 1:
        raise ValueError("rate_limit_requests must be at least 1.")
    if not math.isfinite(rate_limit_window_seconds) or rate_limit_window_seconds <= 0:
        raise ValueError("rate_limit_window_seconds must be a finite value greater than 0.")

    router_tags = list(tags) if tags is not None else ["RAG"]
    deps = list(dependencies) if dependencies is not None else []

    if api_key:
        async def verify_rag_api_key(
            authorization: Optional[str] = Header(None, alias="Authorization"),
            x_api_key: Optional[str] = Header(None, alias="X-API-Key"),
        ) -> None:
            token = None
            if authorization:
                parts = authorization.split(" ", 1)
                if len(parts) == 2 and parts[0].lower() == "bearer":
                    token = parts[1].strip()
            elif x_api_key:
                token = x_api_key.strip()

            if not token or not hmac.compare_digest(token, api_key):
                raise HTTPException(
                    status_code=status.HTTP_401_UNAUTHORIZED,
                    detail="Invalid or missing RAG API key",
                    headers={"WWW-Authenticate": "Bearer"},
                )

        deps.append(Depends(verify_rag_api_key))

    rate_limit_dependency = None
    if rate_limit_requests is not None:
        limiter = SlidingWindowRateLimiter(rate_limit_requests, rate_limit_window_seconds)
        # Auth dependencies are declared as parameters of the limiter so FastAPI resolves
        # them first: if one fails validation (e.g. a missing required header), the
        # limiter is skipped and the rejected request does not consume quota.
        auth_guards = list(deps)

        def enforce_rag_rate_limit(request: Request, response: Response, **_auth_guards: Any) -> None:
            if rate_limit_key_func is not None:
                scope = rate_limit_key_func(request)
                if not isinstance(scope, str) or not scope:
                    raise HTTPException(
                        status_code=status.HTTP_400_BAD_REQUEST,
                        detail="Rate limit key resolver must return a non-empty string.",
                    )
            else:
                authorization = request.headers.get("authorization", "")
                token = ""
                parts = authorization.split(" ", 1)
                if len(parts) == 2 and parts[0].lower() == "bearer":
                    token = parts[1].strip()
                elif request.headers.get("x-api-key"):
                    token = request.headers["x-api-key"].strip()
                if api_key and token:
                    scope = "key:" + hashlib.sha256(token.encode("utf-8")).hexdigest()
                else:
                    client_host = request.client.host if request.client else "unknown"
                    scope = "ip:" + client_host

            allowed, remaining, retry_after = limiter.check(scope)
            response.headers["X-RateLimit-Limit"] = str(rate_limit_requests)
            response.headers["X-RateLimit-Remaining"] = str(remaining)
            if not allowed:
                retry_seconds = max(1, math.ceil(retry_after))
                raise HTTPException(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    detail="RAG API rate limit exceeded.",
                    headers={
                        "Retry-After": str(retry_seconds),
                        "X-RateLimit-Limit": str(rate_limit_requests),
                        "X-RateLimit-Remaining": "0",
                    },
                )

        guard_params = [
            inspect.Parameter(f"_auth_guard_{index}", inspect.Parameter.KEYWORD_ONLY, default=guard)
            for index, guard in enumerate(auth_guards)
        ]
        base_params = [
            param
            for param in inspect.signature(enforce_rag_rate_limit).parameters.values()
            if param.kind is not inspect.Parameter.VAR_KEYWORD
        ]
        enforce_rag_rate_limit.__signature__ = inspect.Signature(  # type: ignore[attr-defined]
            [*base_params, *guard_params]
        )
        rate_limit_dependency = Depends(enforce_rag_rate_limit)

    router = APIRouter(prefix=prefix, tags=router_tags, dependencies=deps)

    def _resolve_engine(request: Request) -> RAGEngine:
        if engine is not None:
            return engine
        if hasattr(request.app.state, "rag_engine") and request.app.state.rag_engine is not None:
            return request.app.state.rag_engine
        if not hasattr(router, "_default_engine"):
            router._default_engine = RAGEngine()  # type: ignore[attr-defined]
        return router._default_engine  # type: ignore[attr-defined]

    @router.post(
        "/query",
        dependencies=[rate_limit_dependency] if rate_limit_dependency is not None else None,
        response_model=RAGQueryResponse,
        summary="Query RAG pipeline",
        description="Retrieve relevant context chunks and synthesize an answer using the configured LLM.",
    )
    async def query_rag(req: RAGQueryRequest, request: Request) -> RAGQueryResponse:
        rag = _resolve_engine(request)
        rag_res = await rag.query(
            query=req.query,
            top_k=req.top_k,
            collection=req.collection,
            filter_metadata=req.filter_metadata,
            mode=req.mode,
            system_prompt=req.system_prompt,
            model=req.model,
            temperature=req.temperature,
        )

        sources = [
            RAGSearchResultItem(
                id=s.document.id,
                content=s.document.content,
                metadata=s.document.metadata,
                score=s.score,
            )
            for s in rag_res.sources
        ]
        return RAGQueryResponse(
            answer=rag_res.answer,
            sources=sources,
            model=rag_res.model,
            tokens_used=rag_res.usage.total_tokens if rag_res.usage else None,
        )

    @router.post(
        "/query/stream",
        summary="Query RAG pipeline with Server-Sent Events (SSE) streaming",
        description="Retrieve relevant context chunks and stream the synthesized answer token-by-token via SSE.",
    )
    async def query_rag_stream(req: RAGQueryRequest, request: Request) -> StreamingResponse:
        rag = _resolve_engine(request)

        async def _event_generator() -> AsyncIterator[str]:
            async for chunk in rag.query_stream(
                query=req.query,
                top_k=req.top_k,
                collection=req.collection,
                filter_metadata=req.filter_metadata,
                mode=req.mode,
                system_prompt=req.system_prompt,
                model=req.model,
                temperature=req.temperature,
            ):
                payload = json.dumps(
                    {
                        "delta": chunk.delta,
                        "model": chunk.model,
                        "finish_reason": chunk.finish_reason,
                    }
                )
                yield f"data: {payload}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(
            _event_generator(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @router.post(
        "/retrieve",
        response_model=RAGRetrieveResponse,
        summary="Retrieve document chunks",
        description="Search for document chunks using vector or hybrid search without LLM synthesis.",
    )
    async def retrieve_chunks(req: RAGRetrieveRequest, request: Request) -> RAGRetrieveResponse:
        rag = _resolve_engine(request)
        results = await rag.retrieve(
            query=req.query,
            top_k=req.top_k,
            collection=req.collection,
            filter_metadata=req.filter_metadata,
            mode=req.mode,
        )
        items = [
            RAGSearchResultItem(
                id=r.document.id,
                content=r.document.content,
                metadata=r.document.metadata,
                score=r.score,
            )
            for r in results
        ]
        return RAGRetrieveResponse(
            query=req.query,
            collection=req.collection,
            results=items,
            count=len(items),
        )

    @router.post(
        "/ingest",
        dependencies=[rate_limit_dependency] if rate_limit_dependency is not None else None,
        response_model=RAGIngestResponse,
        status_code=status.HTTP_201_CREATED,
        summary="Ingest texts",
        description="Embed and store raw text documents into a collection.",
    )
    async def ingest_texts(req: RAGIngestRequest, request: Request) -> RAGIngestResponse:
        rag = _resolve_engine(request)
        doc_ids = await rag.ingest_texts(
            texts=req.texts,
            collection=req.collection,
            metadatas=req.metadatas,
        )
        return RAGIngestResponse(
            document_ids=doc_ids,
            count=len(doc_ids),
            collection=req.collection,
        )

    @router.get(
        "/collections",
        response_model=RAGCollectionsResponse,
        summary="List collections",
        description="List all available collections in the vector store.",
    )
    async def list_collections(request: Request) -> RAGCollectionsResponse:
        rag = _resolve_engine(request)
        if hasattr(rag.vector_store, "list_collections"):
            cols = await rag.vector_store.list_collections()
        else:
            cols = ["default"]
        return RAGCollectionsResponse(collections=cols, count=len(cols))

    @router.delete(
        "/collections/{name}",
        response_model=RAGCollectionDeleteResponse,
        summary="Delete a collection",
        description="Remove a collection and all its indexed documents from the vector store.",
    )
    async def delete_collection(
        name: str = FastAPIPath(..., min_length=1, max_length=128),
        request: Request = None,
    ) -> RAGCollectionDeleteResponse:
        rag = _resolve_engine(request)
        if hasattr(rag.vector_store, "delete_collection"):
            await rag.vector_store.delete_collection(name)
            return RAGCollectionDeleteResponse(collection=name, deleted=True)
        return RAGCollectionDeleteResponse(collection=name, deleted=False)

    return router
