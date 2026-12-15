"""Unit and integration tests for FastAPI RAG endpoints."""

from __future__ import annotations

from typing import Any

import httpx
import pytest
from fastapi import Depends, Header, HTTPException, Request, status

from common_framework.api import create_app, create_rag_router
from common_framework.core.llm import BaseLLMClient, ChatMessage, ChatResponse, TokenUsage
from common_framework.rag.embeddings import MockEmbeddingProvider
from common_framework.rag.engine import RAGEngine
from common_framework.rag.vectorstore import InMemoryVectorStore


class FakeLLMClient(BaseLLMClient):
    """Stub LLM returning a predictable answer referencing context."""

    def __init__(self, answer: str = "FastAPI is a modern web framework."):
        super().__init__()
        self._answer = answer

    async def complete(
        self,
        messages: list[ChatMessage],
        model: str | None = None,
        temperature: float = 0.0,
        max_tokens: int | None = None,
        **kwargs,
    ) -> ChatResponse:
        return ChatResponse(
            content=self._answer,
            model=model or "fake-llm",
            usage=TokenUsage(prompt_tokens=15, completion_tokens=8, total_tokens=23),
        )

    async def structured_complete(
        self,
        response_model: type[Any],
        messages: list[ChatMessage],
        model: str | None = None,
        temperature: float = 0.0,
        **kwargs,
    ) -> Any:
        return response_model()



@pytest.fixture
def test_rag_engine():
    """Create a clean isolated RAGEngine fixture with mock embeddings and fake LLM."""
    store = InMemoryVectorStore()
    emb = MockEmbeddingProvider(dimension=8)
    llm = FakeLLMClient()
    return RAGEngine(vector_store=store, embedding_provider=emb, llm_client=llm)


@pytest.mark.asyncio
async def test_rag_ingest_and_retrieve(test_rag_engine):
    """Test text ingestion and subsequent chunk retrieval."""
    app = create_app(enable_rag_routes=True, rag_engine=test_rag_engine)
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # Ingest documents
        ingest_res = await client.post(
            "/rag/ingest",
            json={
                "texts": [
                    "FastAPI is a modern, fast web framework for building APIs with Python.",
                    "PostgreSQL is a powerful, open-source object-relational database system.",
                ],
                "collection": "tech_docs",
                "metadatas": [{"category": "web"}, {"category": "db"}],
            },
        )
        assert ingest_res.status_code == status.HTTP_201_CREATED
        data = ingest_res.json()
        assert data["count"] == 2
        assert len(data["document_ids"]) == 2
        assert data["collection"] == "tech_docs"

        # Retrieve documents (hybrid mode)
        retrieve_res = await client.post(
            "/rag/retrieve",
            json={
                "query": "FastAPI framework",
                "collection": "tech_docs",
                "top_k": 2,
                "mode": "hybrid",
            },
        )
        assert retrieve_res.status_code == status.HTTP_200_OK
        ret_data = retrieve_res.json()
        assert ret_data["count"] > 0
        assert "FastAPI" in ret_data["results"][0]["content"]
        assert ret_data["results"][0]["metadata"]["category"] == "web"


@pytest.mark.asyncio
async def test_rag_query_synthesis(test_rag_engine):
    """Test end-to-end RAG query synthesis endpoint."""
    # Pre-populate engine
    await test_rag_engine.ingest_texts(
        texts=["Microservices communicate via lightweight protocols like HTTP and gRPC."],
        collection="architecture",
    )

    app = create_app(enable_rag_routes=True, rag_engine=test_rag_engine)
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        res = await client.post(
            "/rag/query",
            json={
                "query": "How do microservices communicate?",
                "collection": "architecture",
                "top_k": 1,
            },
        )
        assert res.status_code == status.HTTP_200_OK
        data = res.json()
        assert "answer" in data
        assert len(data["sources"]) == 1
        assert "microservices" in data["sources"][0]["content"].lower()
        assert data["model"] == "fake-llm"
        assert data["tokens_used"] == 23


@pytest.mark.asyncio
async def test_rag_collection_management(test_rag_engine):
    """Test listing and deleting collections via API."""
    await test_rag_engine.ingest_texts(["Finance article"], collection="finance")
    await test_rag_engine.ingest_texts(["Health article"], collection="health")

    app = create_app(enable_rag_routes=True, rag_engine=test_rag_engine)
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # List collections
        list_res = await client.get("/rag/collections")
        assert list_res.status_code == status.HTTP_200_OK
        collections = list_res.json()["collections"]
        assert "finance" in collections
        assert "health" in collections

        # Delete finance collection
        del_res = await client.delete("/rag/collections/finance")
        assert del_res.status_code == status.HTTP_200_OK
        assert del_res.json() == {"collection": "finance", "deleted": True}

        # Verify finance is removed
        list_res_after = await client.get("/rag/collections")
        collections_after = list_res_after.json()["collections"]
        assert "finance" not in collections_after
        assert "health" in collections_after


@pytest.mark.asyncio
async def test_custom_rag_router_prefix_and_auth(test_rag_engine):
    """Test mounting RAG router with custom prefix and dependency security."""

    async def verify_api_key(x_api_key: str = Header(...)):
        if x_api_key != "secret-token":
            raise HTTPException(status_code=403, detail="Forbidden")
        return x_api_key

    custom_router = create_rag_router(
        engine=test_rag_engine,
        prefix="/api/v1/knowledge",
        tags=["KnowledgeBase"],
        dependencies=[Depends(verify_api_key)],
    )

    app = create_app(enable_healthcheck=False)
    app.include_router(custom_router)
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # Without auth header -> 422 or 403
        unauth_res = await client.get("/api/v1/knowledge/collections")
        assert unauth_res.status_code in (403, 422)

        # With invalid header -> 403
        bad_auth = await client.get(
            "/api/v1/knowledge/collections", headers={"x-api-key": "invalid"}
        )
        assert bad_auth.status_code == 403

        # With valid header -> 200
        good_auth = await client.get(
            "/api/v1/knowledge/collections", headers={"x-api-key": "secret-token"}
        )
        assert good_auth.status_code == 200


@pytest.mark.asyncio
async def test_create_app_with_rag_api_key_authentication(test_rag_engine):
    """Verify built-in rag_api_key security rejects unauthorized requests and allows valid Bearer or X-API-Key."""
    app = create_app(
        enable_rag_routes=True,
        rag_api_key="super-secret-rag-key",
        rag_engine=test_rag_engine,
    )
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # 1. No auth -> 401
        res_no_auth = await client.get("/rag/collections")
        assert res_no_auth.status_code == status.HTTP_401_UNAUTHORIZED
        assert res_no_auth.headers.get("www-authenticate") == "Bearer"

        # 2. Invalid auth -> 401
        res_bad_auth = await client.get(
            "/rag/collections", headers={"Authorization": "Bearer wrong-key"}
        )
        assert res_bad_auth.status_code == status.HTTP_401_UNAUTHORIZED

        # 3. Valid Bearer auth -> 200
        res_bearer = await client.get(
            "/rag/collections", headers={"Authorization": "Bearer super-secret-rag-key"}
        )
        assert res_bearer.status_code == status.HTTP_200_OK

        # 4. Valid X-API-Key auth -> 200
        res_x_api = await client.get(
            "/rag/collections", headers={"X-API-Key": "super-secret-rag-key"}
        )
        assert res_x_api.status_code == status.HTTP_200_OK


@pytest.mark.asyncio
async def test_rag_ingest_payload_validation_and_bounds(test_rag_engine):
    """Verify RAG ingest rejects empty chunks, mismatched metadata lists, and oversized strings."""
    app = create_app(enable_rag_routes=True, rag_engine=test_rag_engine)
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # Empty string chunk
        res_empty = await client.post(
            "/rag/ingest",
            json={"texts": ["   ", "valid chunk"]},
        )
        assert res_empty.status_code == 422

        # Mismatched metadata length
        res_mismatch = await client.post(
            "/rag/ingest",
            json={"texts": ["chunk 1", "chunk 2"], "metadatas": [{"cat": "1"}]},
        )
        assert res_mismatch.status_code == 422

        # Chunk exceeding 100,000 characters
        res_huge = await client.post(
            "/rag/ingest",
            json={"texts": ["a" * 100_001]},
        )
        assert res_huge.status_code == 422


@pytest.mark.asyncio
async def test_rag_rate_limit_returns_retry_after_and_shared_key_quota(test_rag_engine):
    """The configured sliding-window quota covers both query and ingestion by API key."""
    await test_rag_engine.ingest_texts(["Rate limiting protects RAG endpoints."])
    app = create_app(
        enable_rag_routes=True,
        rag_api_key="tenant-key",
        rag_rate_limit_requests=1,
        rag_rate_limit_window_seconds=30,
        rag_engine=test_rag_engine,
    )
    transport = httpx.ASGITransport(app=app)
    headers = {"Authorization": "Bearer tenant-key"}

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        first = await client.post("/rag/ingest", headers=headers, json={"texts": ["first"]})
        blocked = await client.post("/rag/query", headers=headers, json={"query": "rate limiting"})

    assert first.status_code == status.HTTP_201_CREATED
    assert first.headers["x-ratelimit-limit"] == "1"
    assert first.headers["x-ratelimit-remaining"] == "0"
    assert blocked.status_code == status.HTTP_429_TOO_MANY_REQUESTS
    assert int(blocked.headers["retry-after"]) >= 1
    assert blocked.headers["x-ratelimit-remaining"] == "0"


@pytest.mark.asyncio
async def test_rag_rate_limit_can_scope_quota_by_authenticated_tenant(test_rag_engine):
    """An application auth dependency can assign distinct trusted tenant buckets."""
    async def authenticate_tenant(request: Request) -> None:
        tenants = {"tenant-a-credential": "tenant-a", "tenant-b-credential": "tenant-b"}
        tenant_id = tenants.get(request.headers.get("x-tenant-token", ""))
        if tenant_id is None:
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid tenant credential")
        request.state.tenant_id = tenant_id

    app = create_app(
        enable_rag_routes=True,
        rag_api_key="shared-service-key",
        rag_dependencies=[Depends(authenticate_tenant)],
        rag_rate_limit_requests=1,
        rag_rate_limit_window_seconds=30,
        rag_rate_limit_key_func=lambda request: request.state.tenant_id,
        rag_engine=test_rag_engine,
    )
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        headers_a = {"X-API-Key": "shared-service-key", "X-Tenant-Token": "tenant-a-credential"}
        headers_b = {"X-API-Key": "shared-service-key", "X-Tenant-Token": "tenant-b-credential"}
        first_a = await client.post("/rag/ingest", headers=headers_a, json={"texts": ["a"]})
        blocked_a = await client.post("/rag/ingest", headers=headers_a, json={"texts": ["a2"]})
        first_b = await client.post("/rag/ingest", headers=headers_b, json={"texts": ["b"]})

    assert first_a.status_code == status.HTTP_201_CREATED
    assert blocked_a.status_code == status.HTTP_429_TOO_MANY_REQUESTS
    assert first_b.status_code == status.HTTP_201_CREATED


@pytest.mark.asyncio
async def test_rag_rate_limit_does_not_throttle_other_routes(test_rag_engine):
    """Collection listing is outside the FEAT-48 query/ingest throttle scope."""
    app = create_app(
        enable_rag_routes=True,
        rag_api_key="tenant-key",
        rag_rate_limit_requests=1,
        rag_rate_limit_window_seconds=30,
        rag_engine=test_rag_engine,
    )
    transport = httpx.ASGITransport(app=app)
    headers = {"X-API-Key": "tenant-key"}

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        responses = [await client.get("/rag/collections", headers=headers) for _ in range(2)]

    assert all(response.status_code == status.HTTP_200_OK for response in responses)


def test_rag_rate_limit_rejects_invalid_configuration():
    with pytest.raises(ValueError, match="at least 1"):
        create_rag_router(rate_limit_requests=0)
    with pytest.raises(ValueError, match="greater than 0"):
        create_rag_router(rate_limit_requests=1, rate_limit_window_seconds=0)


class _FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def test_sliding_window_limiter_expires_requests():
    """A request becomes available again after it leaves the configured window."""
    from common_framework.api.middleware.security import SlidingWindowRateLimiter

    clock = _FakeClock()
    limiter = SlidingWindowRateLimiter(max_requests=1, window_seconds=10, clock=clock)
    assert limiter.check("tenant-a")[0] is True
    assert limiter.check("tenant-a")[0] is False
    clock.now += 10.5
    allowed, remaining, retry_after = limiter.check("tenant-a")
    assert allowed is True
    assert remaining == 0
    assert retry_after == 0


def test_sliding_window_limiter_rejects_non_finite_windows():
    from common_framework.api.middleware.security import SlidingWindowRateLimiter

    for bad in (float("inf"), float("nan"), 0, -1):
        with pytest.raises(ValueError, match="window_seconds"):
            SlidingWindowRateLimiter(max_requests=1, window_seconds=bad)
        with pytest.raises(ValueError, match="rate_limit_window_seconds"):
            create_rag_router(rate_limit_requests=1, rate_limit_window_seconds=bad)


def test_sliding_window_limiter_fails_closed_without_evicting_active_keys():
    """At capacity, active histories are kept and new keys are denied, not reset."""
    from common_framework.api.middleware.security import SlidingWindowRateLimiter

    clock = _FakeClock()
    limiter = SlidingWindowRateLimiter(max_requests=1, window_seconds=10, clock=clock)
    limiter._max_keys = 2
    assert limiter.check("active-a")[0] is True
    assert limiter.check("active-b")[0] is True

    allowed, remaining, retry_after = limiter.check("new-key")
    assert allowed is False
    assert retry_after == 10
    # The active key's quota history was not evicted, so it is still exhausted.
    assert limiter.check("active-a")[0] is False

    # Once histories expire, capacity is reclaimed and the new key is admitted.
    clock.now += 10.5
    assert limiter.check("new-key")[0] is True


@pytest.mark.asyncio
async def test_rag_rate_limit_skips_quota_when_auth_validation_fails(test_rag_engine):
    """A missing required auth header is rejected before the limiter consumes quota."""

    async def require_custom_header(x_custom: str = Header(...)) -> None:
        return None

    app = create_app(
        enable_rag_routes=True,
        rag_dependencies=[Depends(require_custom_header)],
        rag_rate_limit_requests=1,
        rag_rate_limit_window_seconds=30,
        rag_engine=test_rag_engine,
    )
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        rejected = await client.post("/rag/ingest", json={"texts": ["x"]})
        accepted = await client.post("/rag/ingest", headers={"X-Custom": "ok"}, json={"texts": ["x"]})

    assert rejected.status_code == status.HTTP_422_UNPROCESSABLE_ENTITY
    assert accepted.status_code == status.HTTP_201_CREATED
