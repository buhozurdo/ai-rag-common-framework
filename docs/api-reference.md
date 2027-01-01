# API reference

This page lists the main entry points. For full signatures, read the docstrings in the source, or use your editor's type checker.

## HTTP API (when serving with `create_app`)

The service publishes its own OpenAPI schema. When the service is running:

- Interactive docs: `GET /docs`
- OpenAPI JSON: `GET /openapi.json`

| Method and path | Enabled by | Purpose |
|---|---|---|
| `GET /healthz` | `enable_healthcheck=True` (default) | Liveness: returns `status`, `version` and `env`. |
| `GET /readyz` | `enable_healthcheck=True` (default) | Readiness: returns the default provider and model. |
| `GET /metrics` | `include_metrics=True` (default) and `enable_metrics` | Prometheus exposition format. |
| `POST /rag/query` | `enable_rag_routes=True` | Retrieve context and synthesize an answer. |
| `POST /rag/query/stream` | `enable_rag_routes=True` | Same as `/rag/query`, streamed as server-sent events. |
| `POST /rag/retrieve` | `enable_rag_routes=True` | Return matching chunks and scores, without the LLM. |
| `POST /rag/ingest` | `enable_rag_routes=True` | Add texts with optional metadata to a collection. |
| `GET /rag/collections` | `enable_rag_routes=True` | List collections. |
| `DELETE /rag/collections/{name}` | `enable_rag_routes=True` | Delete a collection. |
| `/mcp/...` | `mcp_server=...` | MCP endpoint, with `mcp_api_key` for bearer authentication. |

Authentication for `/rag/*` uses `Authorization: Bearer <key>` or `X-API-Key: <key>` when `rag_api_key` is set. A missing or wrong key returns `401` with `WWW-Authenticate: Bearer`.

Error bodies use a stable shape: `{"error": "<code>", "message": "...", ...}`. Common codes are `rate_limit_exceeded` (429), `authentication_failed` (401), `model_not_found` (404), `tool_not_found` (404), `tool_execution_failed` (400), `upstream_provider_error` (502) and `structured_output_validation_failed` (502).

## `create_app(...)`

Defined in `common_framework.api.app`. The arguments you will use most:

| Argument | Default | Meaning |
|---|---|---|
| `title`, `version`, `description` | service defaults | OpenAPI metadata. |
| `cors_origins`, `cors_methods`, `cors_headers` | `["*"]` | CORS policy. Credentials are enabled only with explicit origins. |
| `enable_rag_routes` | `False` | Mount the `/rag` routes. |
| `rag_engine` | `None` | The `RAGEngine` the routes use. |
| `rag_api_key` | `None` | Require this key on `/rag/*`. |
| `rag_rate_limit_requests`, `rag_rate_limit_window_seconds` | `None`, `60.0` | Sliding-window limit per key or client IP. |
| `rag_rate_limit_key_func` | `None` | Custom limit key, such as a verified tenant. |
| `mcp_server`, `mcp_prefix`, `mcp_api_key` | `None`, `/mcp`, `None` | Mount an MCP server. |
| `mcp_disable_dns_protection` | `False` | Turn off DNS-rebinding checks. Leave this off. |
| `settings` | `get_settings()` | Framework settings object. |

## RAG

| Symbol | Module | Notes |
|---|---|---|
| `RAGEngine` | `common_framework.rag.engine` | `ingest_documents`, `ingest_texts`, `ingest_loader`, `retrieve`, `query`, `query_stream`, plus `*_sync` wrappers. |
| `Document`, `SearchResult`, `RAGResponse` | `common_framework.rag.models` | Core data models. `RAGResponse` has `answer`, `sources`, `model` and `usage`. |
| `RecursiveTextSplitter` | `common_framework.rag.splitters` | Splits on paragraphs, then lines, spaces and characters. |
| `InMemoryVectorStore` | `common_framework.rag.vectorstore` | Process-local store, for tests and small workloads. |
| `SQLiteVectorStore` | `common_framework.rag.storage.sqlite` | Embedded store with FTS5 hybrid search. `db_path`, `base_dir`, `use_numpy`. |
| `PostgresVectorStore` | `common_framework.rag.storage.postgres` | pgvector store. `dsn` or an injected pool. |
| `MockEmbeddingProvider`, `EmbeddingFactory` | `common_framework.rag.embeddings` | Use the mock for tests only. |
| `DirectoryLoader`, `TextLoader`, `MarkdownLoader`, `CSVLoader`, `HTMLLoader`, `PDFLoader` | `common_framework.rag.loaders` | Load files into `Document` objects. |

## LLM clients

| Symbol | Module | Notes |
|---|---|---|
| `LLMFactory.create(provider=None, ...)` | `common_framework.core.llm` | Builds a client from settings. `with_fallbacks=True` and `circuit_breaker=...` add resilience. |
| `LLMFactory.create_with_fallbacks(providers)` | `common_framework.core.llm` | Ordered failover across providers. |
| `BaseLLMClient` | `common_framework.core.llm` | Implement `complete` and `structured_complete` for a custom provider. |
| `ChatMessage`, `ChatResponse`, `TokenUsage` | `common_framework.core.llm` | Request and response types. |
| `SemanticCache` | `common_framework.core.cache` | Caches answers for similar queries. |

## Agents and workflows

| Symbol | Module | Notes |
|---|---|---|
| `ReActAgent(llm_client, tools, memory, approval_hook, max_iterations, system_prompt)` | `common_framework.agents.react` | `await run(query)` returns `AgentResponse` (`output`, `steps`, `iterations`, `success`, `token_usage`). |
| `StateGraph`, `START`, `END` | `common_framework.agents.workflow` | Directed workflow. `run` and `run_sync`. |
| `SQLiteCheckpointSaver` | `common_framework.agents.checkpoints` | Persists workflow checkpoints. |
| `AgentSupervisor` | `common_framework.agents.supervisor` | Delegates work to specialist agents. |
| `ConversationBufferMemory`, `VectorMemory` | `common_framework.agents.memory` | Short-term and long-term memory. |
| `CallableApprovalHook`, `QueueApprovalHook`, `AutoApprovalHook` | `common_framework.agents.hitl` | Human-in-the-loop approval. |

## Tools and MCP

| Symbol | Module | Notes |
|---|---|---|
| `@tool(name=..., description=..., requires_approval=...)` | `common_framework.tools.base` | Declares a reusable tool. Also registered in `global_tool_registry`. |
| `ToolRegistry`, `global_tool_registry` | `common_framework.tools.registry` | Tool lookup. |
| `create_mcp_server(name, version, instructions)` | `common_framework.mcp.server` | Returns a `FrameworkMCPServer` with `tool`, `add_tool`, `run_stdio` and `run_sse`. |
| `FrameworkMCPClient` | `common_framework.mcp.client` | Client for external MCP servers. |

## Command line

| Command | Purpose |
|---|---|
| `ai-rag version` | Show version and runtime environment. |
| `ai-rag doctor` | Check environment variables, API keys and service health. |
| `ai-rag init NAME` | Scaffold a new service project. |
| `ai-rag run-server --app module:attr --host --port --reload` | Serve a FastAPI app with uvicorn. |
| `ai-rag run-mcp --transport stdio\|sse` | Run the MCP server. |
| `ai-rag repl` | Interactive tool playground. |
| `ai-rag audit` | Inspect the audit ledger. |
