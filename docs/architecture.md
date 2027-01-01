# Architecture

The framework is organized as independent layers. Each layer depends only on the layers below it, and optional layers are only imported when their extras are installed.

```
            ┌───────────────────────────────────────────────┐
  Transport │  api (FastAPI app, RAG routes, MCP over SSE)  │  mcp (server, client)
            ├───────────────────────────────────────────────┤
  Behavior  │  agents (ReAct, StateGraph, supervisor, HITL) │  tools (registry, sandbox)
            ├───────────────────────────────────────────────┤
  Knowledge │  rag (engine, splitters, loaders, strategies)  │  eval, guardrails
            ├───────────────────────────────────────────────┤
  Platform  │  core (LLM clients, fallback, cache, config)  │  governance, observability
            └───────────────────────────────────────────────┘
```

## Layers

| Package | Responsibility | Key types |
|---|---|---|
| `common_framework.core` | Provider clients, fallback chains, circuit breaker, semantic cache, settings, exceptions | `LLMFactory`, `BaseLLMClient`, `FallbackLLMClient`, `ResilientLLMClient`, `SemanticCache`, `Settings` |
| `common_framework.rag` | Ingestion, splitting, embedding, vector storage, retrieval and synthesis | `RAGEngine`, `Document`, `RecursiveTextSplitter`, `InMemoryVectorStore`, `SQLiteVectorStore`, `PostgresVectorStore`, `DirectoryLoader` |
| `common_framework.agents` | Reasoning loops and stateful workflows | `ReActAgent`, `StateGraph`, `AgentSupervisor`, `ConversationBufferMemory`, `VectorMemory`, `SQLiteCheckpointSaver` |
| `common_framework.tools` | Tool definitions, registry and code sandbox | `@tool`, `ToolRegistry`, code interpreter |
| `common_framework.mcp` | Model Context Protocol client and server | `create_mcp_server`, `FrameworkMCPServer`, `FrameworkMCPClient` |
| `common_framework.api` | FastAPI factory, RAG routes, security middleware | `create_app`, `create_rag_router` |
| `common_framework.guardrails` | Prompt-injection checks and PII sanitization | `PromptGuardrail`, `PIISanitizer` |
| `common_framework.eval` | Groundedness and hallucination heuristics, RAG triad scoring | `RAGTriadEvaluator`, `HallucinationDetector` |
| `common_framework.governance` | Budget enforcement and cryptographic audit events | `BudgetEnforcer`, audit ledger |
| `common_framework.observability` | Token and cost tracking, Prometheus metrics, OpenTelemetry tracing | `TokenCostTracker`, `create_metrics_router` |

## Request flow for `POST /rag/query`

1. `create_app` applies CORS, exception handlers and, when configured, the RAG API key and rate limiter.
2. The route calls `RAGEngine.query`.
3. The engine checks the semantic cache, then retrieves chunks with hybrid (BM25 + vector) or dense search. It optionally reranks them.
4. Retrieved text is wrapped in `<context>` and `<document>` tags and the system prompt marks it as untrusted data. Run `PromptGuardrail` on user input when you need an explicit injection check.
5. The configured `LLMFactory` client, optionally a `FallbackLLMClient`, generates the answer. Token usage is recorded.
6. The route returns a `RAGResponse` with the answer, sources, model and usage.

## Design rules

- **Zero-bloat core.** `pydantic`, `pydantic-settings`, `httpx` and `typing-extensions` are the only required dependencies.
- **Secure by default.** Provider base URLs are checked against SSRF, API keys are `SecretStr`, and the MCP server requires authentication.
- **Async first.** Sync wrappers such as `run_sync` and `query_sync` exist for scripts and notebooks. Do not call them from inside a running event loop.
- **Stable public API.** Exports are listed in `common_framework/__init__.py`. Deprecated parameters emit `FrameworkDeprecationWarning`. See the [changelog](https://github.com/buhozurdo/ai-rag-common-framework/blob/main/CHANGELOG.md) for version history.
