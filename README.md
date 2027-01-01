# AI RAG Common Framework

[![PyPI](https://img.shields.io/pypi/v/ai-rag-common-framework.svg)](https://pypi.org/project/ai-rag-common-framework/)
[![Python](https://img.shields.io/pypi/pyversions/ai-rag-common-framework.svg)](https://pypi.org/project/ai-rag-common-framework/)
[![CI](https://github.com/buhozurdo/ai-rag-common-framework/actions/workflows/ci.yml/badge.svg)](https://github.com/buhozurdo/ai-rag-common-framework/actions/workflows/ci.yml)
[![License](https://img.shields.io/pypi/l/ai-rag-common-framework.svg)](LICENSE)

**A lightweight, typed Python foundation for production RAG pipelines, MCP servers, and multi-agent workflows, with four core dependencies and no lock-in to any LLM provider.**

[Documentation (English)](https://github.com/buhozurdo/ai-rag-common-framework/wiki/en-Home) | [Documentación (Español)](https://github.com/buhozurdo/ai-rag-common-framework/wiki/es-Home) | [API Cheat Sheet](https://github.com/buhozurdo/ai-rag-common-framework/wiki/en-API-CHEATSHEET) | [Changelog](CHANGELOG.md)

---

## Why this framework

| | |
|---|---|
| **Small and inspectable** | Core dependencies are `pydantic`, `pydantic-settings`, `httpx` and `typing-extensions`. No hidden prompts, no heavy abstraction layers, and every component is a typed class you can read, test and replace. |
| **Adopt one piece at a time** | Use only the LLM client, or only the vector store, or only the MCP adapter. Nothing forces you to take the whole stack. |
| **Built for production** | Provider failover with circuit breaking, semantic caching, durable workflow checkpoints, human-in-the-loop approvals, prompt-injection and PII guardrails, cost tracking, Prometheus metrics and OpenTelemetry-style tracing. |
| **Provider independent** | One async interface for OpenAI, Gemini, Anthropic, Ollama, DeepSeek, Groq and vLLM. Switching or combining providers is a configuration change, not a rewrite. |

## Who it is for

- **Developers** building RAG systems, agents or AI microservices who want typed building blocks instead of glue code.
- **Tech Leads and Architects** who need predictable behavior, a small dependency surface, swappable storage and clear failure modes.
- **Engineering Directors** evaluating a foundation that reduces vendor lock-in, keeps data under your control (embedded SQLite or your own PostgreSQL), and ships with security, cost and observability controls from day one.

---

## Quickstart

Requires Python 3.11 or newer.

```bash
pip install "ai-rag-common-framework[mcp]"
```

This example needs **no API keys and no external services**. It ingests documents, retrieves context, and exposes the pipeline as an MCP tool.

```python
import asyncio
from common_framework import (
    Document, InMemoryVectorStore, MockEmbeddingProvider,
    RAGEngine, RecursiveTextSplitter, create_mcp_server,
)

async def main() -> None:
    engine = RAGEngine(
        vector_store=InMemoryVectorStore(),
        embedding_provider=MockEmbeddingProvider(dimension=32),
        default_splitter=RecursiveTextSplitter(chunk_size=120, chunk_overlap=20),
    )

    await engine.ingest_documents([
        Document(
            id="doc-arch",
            content="The framework uses a hexagonal modular architecture that separates "
                    "LLM abstractions, MCP tooling and vector storage into isolated modules.",
            metadata={"category": "architecture"},
        ),
    ])

    for hit in await engine.retrieve("What is the architecture?", top_k=1):
        print(f"{hit.score:.2f}  {hit.document.content}")

    # Export the RAG pipeline as an MCP tool in one line
    server = create_mcp_server(name="rag-service")
    server.add_tool(engine.as_tool(name="search_docs", description="Search project docs."))
    print([t.name for t in await server.list_tools()])

asyncio.run(main())
```

A runnable version lives in [`examples/basic/simple_rag_demo.py`](examples/basic/simple_rag_demo.py). The mock embedder is for demos and tests only; use a real embedding provider in production.

### Then connect a real model

Local and free with [Ollama](https://ollama.com), or any hosted provider by setting its API key in `.env`:

```python
import asyncio
from common_framework import ChatMessage, LLMFactory, Role

async def main() -> None:
    client = LLMFactory.create("ollama", model="llama3.2")  # or "openai", "gemini", "anthropic", ...
    reply = await client.complete([ChatMessage(role=Role.USER, content="Say hello in one line.")])
    print(reply.content)

asyncio.run(main())
```

Configuration is read from environment variables or a `.env` file (see `.env.example`):

```env
DEFAULT_LLM_PROVIDER=gemini
DEFAULT_LLM_MODEL=gemini-2.5-flash
GEMINI_API_KEY=<your-key>
```

Run `ai-rag doctor` at any time to check your Python version, settings, API keys, local model reachability and optional dependencies.

---

## Architecture at a glance

```mermaid
flowchart LR
    App[Your application / FastAPI / CLI] --> RAG[RAGEngine]
    App --> Agents[ReActAgent / AgentSupervisor / StateGraph]
    App --> MCP[MCP server and client]
    RAG --> LLM[Unified LLM client<br/>failover, cache, structured output]
    Agents --> LLM
    RAG --> Store[(Vector store<br/>In-memory / SQLite / PostgreSQL)]
    Agents --> Tools[Tool registry]
    MCP --> Tools
    LLM --> Providers[OpenAI, Gemini, Anthropic, Ollama, ...]
    Guard[Guardrails and observability] -.-> LLM
    Guard -.-> Agents
```

| Capability | What you get |
|---|---|
| **LLM and resilience** | Async clients for 7 provider families, `FallbackLLMClient` with circuit breaking, streaming, `SemanticCache`, multimodal messages, native tool calling, Pydantic structured outputs. |
| **RAG and storage** | `RAGEngine`; `InMemoryVectorStore`, embedded `SQLiteVectorStore` (FTS5), `PostgresVectorStore` (pgvector, HNSW/IVFFlat, JSONB filters); BM25 plus Reciprocal Rank Fusion hybrid search; HyDE and multi-query; rerankers; collections for multi-tenancy. |
| **Agents and workflows** | `ReActAgent`, `AgentSupervisor`, `StateGraph` with `SQLiteCheckpointSaver`, pause-and-resume via `interrupt_before` / `interrupt_after`, conversation and vector memory, human approval hooks. |
| **Tools and MCP** | `@tool` decorator with automatic JSON schemas, MCP server and client (stdio and SSE), one-line `engine.as_tool()`. |
| **Security** | `PromptGuardrail`, `PIISanitizer`, sandboxed `CodeInterpreter`, SSRF URL validation, path-traversal guards, optional API-key auth on the MCP mount. |
| **Observability and quality** | `TokenCostTracker`, Prometheus-format metrics, W3C `traceparent` tracing, `RAGTriadEvaluator`, `HallucinationDetector`. |
| **Developer CLI** | `ai-rag doctor`, `repl`, `init` (project scaffolding), `run-mcp`, `version`. |

### How it differs from full-stack orchestration frameworks

This project is deliberately a **toolkit, not a platform**: fewer abstractions, a small dependency tree, and plain typed Python you can step through in a debugger. If you are moving existing code, see the [migration guide](https://github.com/buhozurdo/ai-rag-common-framework/wiki/en-04-03-migration-from-langchain-and-llamaindex).

---

## Production readiness

| Area | What to know |
|---|---|
| **Storage** | `SQLiteVectorStore` suits single-node services. SQLite serializes writes, so for many concurrent writers use `PostgresVectorStore`. |
| **Resilience** | Register several providers in `FallbackLLMClient`; upstream rate limits (HTTP 429) surface as `RateLimitError`. Pair with `SemanticCache` to avoid duplicate calls. |
| **Structured output** | Models can return non-conforming JSON, which raises `StructuredOutputError`. Use `temperature=0.0` and flat Pydantic models to reduce it. |
| **Security** | Provider URLs are validated against SSRF (cloud metadata and link-local ranges are blocked). Treat retrieved documents as untrusted input; the default RAG prompt already instructs the model to do so. |
| **Optional extras** | API, MCP and PostgreSQL features need their extras installed; importing without them raises an explicit error. |
| **Versioning** | The project follows [Semantic Versioning](https://semver.org/) and is currently on the `0.x` line, so minor releases may include API changes. Pin a version in production and read the [Changelog](CHANGELOG.md) before upgrading. |
| **Quality** | MIT licensed, with an automated test suite of 440+ tests run in CI. |

The [Production Runbook](https://github.com/buhozurdo/ai-rag-common-framework/wiki/en-05-02-troubleshooting-and-production-runbook) and [Enterprise Architecture guide](https://github.com/buhozurdo/ai-rag-common-framework/wiki/en-05-01-enterprise-architecture-slas-observability-and-finops) cover SLAs, observability and FinOps in depth.

---

## Deployment

The repository ships production artifacts for running the API as a container:

| File | Purpose |
|---|---|
| `Dockerfile` | Multi-stage build on `python:3.12-slim`. Runs as a non-root user (UID 10001) and exposes a `/healthz` health check. Serves `APP_FACTORY` (default `common_framework.api.app:create_app`). |
| `docker-compose.yml` | Local or single-host stack. Add `--profile db` to include PostgreSQL with pgvector. |
| `deploy/kubernetes/` | Namespace, Deployment with startup, liveness and readiness probes, Service, ConfigMap, PodDisruptionBudget and a secret template. |

```bash
docker build -t ai-rag-service .
docker run --rm -p 8000:8000 --env-file .env ai-rag-service
curl http://localhost:8000/healthz
```

To serve your own application, build on top of the image or set `APP_FACTORY=my_service.main:create_app`. Keep secrets out of the image: provide them at runtime via `--env-file`, Compose `env_file`, or Kubernetes Secrets.

## Installation options

```bash
pip install ai-rag-common-framework
```

| Extra | Command | Adds |
|---|---|---|
| API gateway | `pip install "ai-rag-common-framework[api]"` | FastAPI, Uvicorn |
| MCP | `pip install "ai-rag-common-framework[mcp]"` | MCP SDK (2.x) |
| Vector / PostgreSQL | `pip install "ai-rag-common-framework[rag]"` | pgvector, asyncpg, NumPy |
| Everything | `pip install "ai-rag-common-framework[all]"` | `mcp`, `api`, `rag` and test tooling |

---

## Usage examples

### 1. Structured outputs with provider failover

```python
import asyncio
from pydantic import BaseModel, Field
from common_framework import ChatMessage, FallbackLLMClient, LLMFactory, Role

class ArticleSummary(BaseModel):
    title: str
    key_points: list[str] = Field(description="3-5 bullet points")
    sentiment: str = Field(description="positive, neutral, or negative")

async def main() -> None:
    client = FallbackLLMClient(clients=[
        LLMFactory.create("openai", model="gpt-4o-mini"),
        LLMFactory.create("gemini", model="gemini-2.5-flash"),
    ])
    result: ArticleSummary = await client.structured_complete(
        messages=[ChatMessage(role=Role.USER, content="Summarize: modular RAG, MCP tools and agent workflows.")],
        response_model=ArticleSummary,
    )
    print(result.title, result.key_points, result.sentiment)

asyncio.run(main())
```

### 2. Embedded SQLite vector store with hybrid search

```python
import asyncio
from common_framework import RAGEngine, SQLiteVectorStore

async def main() -> None:
    engine = RAGEngine(vector_store=SQLiteVectorStore(db_path="knowledge.db"))
    await engine.ingest_texts([
        "Authentication is handled via Bearer JWT tokens in the Authorization header.",
        "Database backups run nightly at 03:00 UTC to an isolated bucket.",
    ])
    # retrieve() returns ranked chunks; query() adds an LLM-written, source-cited answer
    for hit in await engine.retrieve("How is authentication implemented?", mode="hybrid", top_k=2):
        print(f"{hit.score:.3f}  {hit.document.content}")

asyncio.run(main())
```

### 3. Stateful workflow with human-in-the-loop pause and resume

```python
import asyncio
from common_framework import END, START, SQLiteCheckpointSaver, StateGraph

def analyze(state: dict) -> dict:
    return {"risk_score": 85}

def route(state: dict) -> str:
    return "high_risk" if state["risk_score"] > 50 else "low_risk"

def escalate(state: dict) -> dict:
    return {"status": "Escalated for manual review"}

def approve(state: dict) -> dict:
    return {"status": "Auto-approved"}

async def main() -> None:
    graph = (
        StateGraph(interrupt_before=["escalate"])  # pause for a human before this node
        .add_node("analyze", analyze)
        .add_node("escalate", escalate)
        .add_node("approve", approve)
        .add_edge(START, "analyze")
        .add_conditional_edges("analyze", route, {"high_risk": "escalate", "low_risk": "approve"})
        .add_edge("escalate", END)
        .add_edge("approve", END)
    )
    saver = SQLiteCheckpointSaver("workflow.db")

    paused = await graph.run({"query": "Audit Q3"}, checkpointer=saver, thread_id="case-42")
    print(paused.interrupted, paused.interrupted_at)  # True escalate

    # Later (even from another process): resume the same thread
    done = await graph.run(checkpointer=saver, thread_id="case-42")
    print(done.state["status"])

asyncio.run(main())
```

### 4. Sandboxed code execution

```python
import asyncio
from common_framework import CodeInterpreter

async def main() -> None:
    result = await CodeInterpreter(timeout=5.0).run(
        "import statistics\nprint(statistics.mean([10.2, 14.5, 18.9]))"
    )
    print(result.stdout)

asyncio.run(main())
```

### 5. FastAPI service with RAG routes and an authenticated MCP endpoint

```python
from common_framework import RAGEngine, create_app, create_mcp_server

mcp = create_mcp_server(name="gateway-mcp")

@mcp.tool(name="status", description="Get cluster health status")
def get_status() -> dict[str, str]:
    return {"cluster": "us-east-1", "health": "green"}

app = create_app(
    title="AI Knowledge Gateway",
    enable_rag_routes=True,
    rag_engine=RAGEngine(),
    mcp_server=mcp,
    mcp_prefix="/mcp",
    mcp_api_key="<your-secret-token>",  # load from an environment variable in real deployments
)
# Run with: uvicorn main:app --host 0.0.0.0 --port 8000
```

### 6. Command line

```bash
ai-rag doctor                       # check environment, keys and services (add --json for CI)
ai-rag repl                         # interactive playground
ai-rag init --dir ./my_ai_service   # scaffold a starter microservice
ai-rag run-mcp --transport stdio    # run a standalone MCP server (stdio or sse)
```

---

## Learn more

| I want to... | Go to |
|---|---|
| Understand the design | [System philosophy and design](https://github.com/buhozurdo/ai-rag-common-framework/wiki/en-01-01-system-philosophy-and-design) |
| Build my first RAG app | [Quickstart guide](https://github.com/buhozurdo/ai-rag-common-framework/wiki/en-02-01-quickstart-your-first-rag) |
| Find a recipe for my use case | [Practical and advanced recipes](https://github.com/buhozurdo/ai-rag-common-framework/wiki/en-04-01-practical-and-advanced-recipes) |
| Configure providers and storage | [Installation, configuration and environments](https://github.com/buhozurdo/ai-rag-common-framework/wiki/en-02-02-installation-configuration-and-environments) |
| Run it in production | [Enterprise architecture, SLAs and observability](https://github.com/buhozurdo/ai-rag-common-framework/wiki/en-05-01-enterprise-architecture-slas-observability-and-finops) |
| Fix a problem | [Troubleshooting runbook](https://github.com/buhozurdo/ai-rag-common-framework/wiki/en-05-02-troubleshooting-and-production-runbook) |
| See what changed | [Changelog](CHANGELOG.md) |
| Contribute | [CONTRIBUTING.md](CONTRIBUTING.md) |

Report bugs and request features on [GitHub Issues](https://github.com/buhozurdo/ai-rag-common-framework/issues).

## License

Released under the [MIT License](LICENSE).
