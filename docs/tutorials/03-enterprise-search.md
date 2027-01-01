# Tutorial 3: Enterprise search over your documents

You will index a folder of documents, store the vectors in SQLite (or PostgreSQL with pgvector in production), and serve authenticated, rate-limited search and answer endpoints.

**You need:** `pip install "ai-rag-common-framework[api]"`, and a provider key for answer synthesis. Search works without one if you use `/rag/retrieve`.

## 1. Load and split documents

`DirectoryLoader` walks a folder and picks a loader by extension: `.txt`, `.md`, `.csv`, `.html` and `.pdf` are supported.

```python
from common_framework import DirectoryLoader, RecursiveTextSplitter

docs = DirectoryLoader("./knowledge-base").load()
splitter = RecursiveTextSplitter(chunk_size=800, chunk_overlap=120)
```

Each loaded `Document` keeps its source path in `metadata`, so you can filter by it and show it as a citation.

## 2. Choose a vector store

For a single node, use the embedded SQLite store. It has no server and supports hybrid search through FTS5.

```python
from common_framework import SQLiteVectorStore

store = SQLiteVectorStore(db_path="./data/rag.db", base_dir="./data")
```

For many concurrent writers or a shared index, use PostgreSQL with pgvector (`pip install "ai-rag-common-framework[rag]"`):

```python
from common_framework import PostgresVectorStore

store = PostgresVectorStore(dsn="postgresql://rag:***@db:5432/rag")
```

Keep the DSN in a secret. Do not put it in source code.

## 3. Build the engine and ingest

```python
import asyncio
from common_framework import LLMFactory, MockEmbeddingProvider, RAGEngine

async def build_index() -> None:
    engine = RAGEngine(
        vector_store=store,
        embedding_provider=MockEmbeddingProvider(dimension=384),  # replace with a real embedding provider in production
        llm_client=LLMFactory.create(),
        default_splitter=splitter,
    )
    ids = await engine.ingest_documents(docs, collection="handbook")
    print(f"Indexed {len(ids)} chunks")

asyncio.run(build_index())
```

`MockEmbeddingProvider` is for tests and demos. Its vectors are not semantic, so search quality will be poor. Use a real embedding provider before you evaluate quality.

## 4. Serve search with an API key and a rate limit

```python
import os
from common_framework import create_app, RAGEngine

app = create_app(
    title="Enterprise Search",
    enable_rag_routes=True,
    rag_engine=engine,  # the engine from step 3
    rag_api_key=os.environ["RAG_API_KEY"],
    rag_rate_limit_requests=60,          # per key, per window
    rag_rate_limit_window_seconds=60.0,
)
```

Run it with `ai-rag run-server --app search_app:app`. Then:

```bash
curl -s -X POST http://localhost:8000/rag/retrieve \
  -H "Authorization: Bearer $RAG_API_KEY" -H "Content-Type: application/json" \
  -d '{"query": "vacation policy", "collection": "handbook", "top_k": 4}'

curl -s -X POST http://localhost:8000/rag/query \
  -H "X-API-Key: $RAG_API_KEY" -H "Content-Type: application/json" \
  -d '{"query": "How many vacation days do I get?", "collection": "handbook"}'
```

`/rag/retrieve` returns chunks and scores. `/rag/query` returns a synthesized `answer`, the `sources` and token usage. Both accept `mode` (`hybrid` or `dense`) and `filter_metadata`.

Rate limits are kept in process memory. With several workers or replicas, use a shared limiter or enforce limits at your gateway.

## 5. Restrict results to a tenant

Filter by metadata on every request. Set the filter on the server, not from a value the caller supplies:

```python
app = create_app(
    enable_rag_routes=True,
    rag_engine=engine,
    rag_rate_limit_key_func=lambda request: request.state.tenant_id,  # set by your auth middleware
)
```

Do not take the tenant from an unvalidated header. `rag_rate_limit_key_func` must read an identity your authentication layer has verified.

## Checklist before production

- [ ] A real embedding provider and a measured retrieval quality baseline.
- [ ] Keys, DSNs and API keys loaded from a secret store.
- [ ] `FRAMEWORK_ENV=production` and explicit `cors_origins`.
- [ ] A rate limit at the gateway or a shared limiter when running more than one replica.
- [ ] Stress run from `benchmarks/` on the target hardware.
