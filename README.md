# AI RAG Common Framework

[![PyPI](https://img.shields.io/pypi/v/ai-rag-common-framework.svg)](https://pypi.org/project/ai-rag-common-framework/)
[![Python](https://img.shields.io/pypi/pyversions/ai-rag-common-framework.svg)](https://pypi.org/project/ai-rag-common-framework/)
[![CI](https://github.com/buhozurdo/ai-rag-common-framework/actions/workflows/ci.yml/badge.svg)](https://github.com/buhozurdo/ai-rag-common-framework/actions/workflows/ci.yml)
[![License](https://img.shields.io/pypi/l/ai-rag-common-framework.svg)](LICENSE)

> A modular Python foundation framework for building Retrieval-Augmented Generation (RAG) pipelines, Model Context Protocol (MCP 2.x) servers, autonomous multi-agent workflows, and AI microservices.

**Documentation Hub:** [English Wiki](https://github.com/buhozurdo/ai-rag-common-framework/wiki/en-Home) | [Wiki en Español](https://github.com/buhozurdo/ai-rag-common-framework/wiki/es-Home)

---

## What Problem Does It Solve?

Building AI applications often forces engineering teams to choose between two extremes:
1. **Monolithic AI frameworks** with massive, fragile dependency trees, opaque abstractions, and opinionated runtime behavior that make debugging, latency management, and deployment difficult.
2. **Ad-hoc glue code** written from scratch to connect LLM providers, vector stores, prompt formatting, and tool execution, leading to duplicated maintenance effort and inconsistent error handling.

**AI RAG Common Framework** provides a lightweight, composable alternative centered on Python standard library conventions and minimal base dependencies (`pydantic`, `pydantic-settings`, `httpx`, and `typing-extensions`). It offers typed primitives that can be adopted incrementally: use only the unified LLM client, plug in an embedded SQLite or PostgreSQL vector store, export RAG pipelines as Model Context Protocol (MCP) tools, or coordinate multi-agent graphs with `StateGraph` and `ReActAgent`.

### Who Is It For?
- **Python Backend & AI Engineers** building RAG systems or AI-assisted microservices who need inspectable, typed primitives without mandatory external services.
- **Tool & Platform Developers** exposing domain APIs to LLMs through the Model Context Protocol (MCP 2.x via stdio or SSE).
- **Engineering Teams** seeking structured outputs, multi-provider failover routing, and stateful agent coordination without adopting monolithic dependencies.

---

## First Run: In-Memory RAG & MCP Tool

This initial walkthrough demonstrates document ingestion, vector retrieval, and single-line MCP tool export using an in-memory vector store. It requires **no external database** and **no third-party API keys**.

### Prerequisites
- **Python**: Version `3.11` or higher (verified via `pyproject.toml`).
- **Package installation**: Install with the `mcp` extra so the MCP server adapter is available:
  ```bash
  pip install "ai-rag-common-framework[mcp]"
  ```
- **External services**: None required for this demo.

### Running the Example

Run the existing demo script directly from the repository root:

```bash
python examples/basic/simple_rag_demo.py
```

*(Alternatively, you can place the following code in a file named `main.py` and run `python main.py`):*

```python
import asyncio
from common_framework import (
    Document,
    InMemoryVectorStore,
    MockEmbeddingProvider,
    RAGEngine,
    RecursiveTextSplitter,
    create_mcp_server,
)

async def main() -> None:
    print("=== AI RAG Common Framework - RAG Demo ===\n")

    # 1. Initialize RAG Engine components (zero external databases needed!)
    vector_store = InMemoryVectorStore()
    embedding_provider = MockEmbeddingProvider(dimension=32)
    splitter = RecursiveTextSplitter(chunk_size=120, chunk_overlap=20)

    engine = RAGEngine(
        vector_store=vector_store,
        embedding_provider=embedding_provider,
        default_splitter=splitter,
    )

    # 2. Ingest sample knowledge base documents
    sample_docs = [
        Document(
            id="doc-arch",
            content=(
                "The AI RAG Common Framework uses a hexagonal modular architecture. "
                "It separates core LLM abstractions, MCP tooling, and vector storage into isolated modules."
            ),
            metadata={"category": "architecture", "author": "BuhoZurdo"},
        ),
        Document(
            id="doc-mcp",
            content=(
                "Model Context Protocol (MCP) is an open protocol standard that lets LLMs "
                "securely communicate with external data sources, prompts, and tools via stdio and SSE."
            ),
            metadata={"category": "protocols", "author": "Anthropic"},
        ),
    ]

    print("Ingesting documents into vector store...")
    chunk_ids = await engine.ingest_documents(sample_docs)
    print(f"Ingested {len(chunk_ids)} chunks into vector store.\n")

    # 3. Retrieve relevant context
    query = "What is the architecture of the framework?"
    print(f"Query: {query!r}")
    results = await engine.retrieve(query, top_k=1)
    for r in results:
        print(f"Top Result (Score: {r.score:.4f}):\n{r.document.content}\n")

    # 4. Export RAG as an MCP Tool in one line!
    rag_tool = engine.as_tool(
        name="search_project_docs",
        description="Search internal project architectural documentation.",
    )
    print(f"Generated RAG Tool: {rag_tool.name} (Schema parameters: {list(rag_tool.parameters_schema.get('properties', {}).keys())})")

    # 5. Attach RAG Tool to MCP Server
    mcp_server = create_mcp_server(name="rag-mcp-service", version="0.3.0-alpha")
    mcp_server.add_tool(rag_tool)
    tools = await mcp_server.list_tools()
    print(f"MCP Server Tools: {[t.name for t in tools]}")

if __name__ == "__main__":
    asyncio.run(main())
```

### Expected Output

```
=== AI RAG Common Framework - RAG Demo ===

Ingesting documents into vector store...
Ingested 4 chunks into vector store.

Query: 'What is the architecture of the framework?'
Top Result (Score: 1.0000):
The AI RAG Common Framework uses a hexagonal modular architecture. It separates core LLM abstractions, MCP tooling, and

Generated RAG Tool: search_project_docs (Schema parameters: ['query'])
MCP Server Tools: ['search_project_docs']
```

---

## Paths by Need

Use this navigation guide to locate the appropriate documentation, code, or guide based on your current goal:

| I want to... (Quiero…) | Start here (Empieza aquí) | What you'll find (Qué encontrarás) |
|---|---|---|
| **Test the project without external services** | [First Run](#first-run-in-memory-rag--mcp-tool) and [CLI REPL](#6-command-line-interface-ai-rag) | In-memory RAG pipeline, interactive developer playground (`ai-rag repl`), and zero-credential walkthroughs. |
| **Understand system design and architecture** | [System Philosophy & Design](https://github.com/buhozurdo/ai-rag-common-framework/wiki/en-01-01-system-philosophy-and-design) | Hexagonal architecture, boundary decoupling, and patterns for RAG and autonomous agents. |
| **Solve a documented use case** | [Practical & Advanced Recipes](https://github.com/buhozurdo/ai-rag-common-framework/wiki/en-04-01-practical-and-advanced-recipes) | Code recipes for hybrid retrieval, multi-agent supervision, code sandboxing, and FastAPI integration. |
| **Configure LLM and storage integrations** | [Configuration](#quick-configuration) and [Environments Guide](https://github.com/buhozurdo/ai-rag-common-framework/wiki/en-02-02-installation-configuration-and-environments) | `.env` variables for Gemini, OpenAI, Anthropic, Ollama, SQLite, and PostgreSQL (`pgvector`). |
| **Diagnose environment and operational limits** | [Diagnostics & Operational Limits](#diagnostics-and-operational-limits) | Built-in `ai-rag doctor` health checks, known failure modes, and the [Troubleshooting Runbook](https://github.com/buhozurdo/ai-rag-common-framework/wiki/en-05-02-troubleshooting-and-production-runbook). |
| **Contribute or run the test suite** | [Development & Testing](#development--testing) and [Testing & CI Guide](https://github.com/buhozurdo/ai-rag-common-framework/wiki/en-04-02-testing-mocking-and-cicd) | Editable installation, running `pytest` with coverage, and [GitHub Issues](https://github.com/buhozurdo/ai-rag-common-framework/issues). |

---

## Diagnostics and Operational Limits

### Environment Health Check (`ai-rag doctor`)

The framework includes a diagnostic command to inspect your environment, configuration, and dependencies before running services:

```bash
# Standard console diagnostic check
ai-rag doctor

# Machine-readable JSON output for CI/CD pipelines
ai-rag doctor --json

# Run diagnostics without network reachability probes
ai-rag doctor --no-network
```

*(If running directly from source without entry point scripts installed, invoke via `python -m common_framework.cli doctor`).*

#### What `doctor` Verifies
Based on `src/common_framework/cli/doctor.py`, the diagnostic engine checks:
1. **Python Version**: Confirms Python runtime is $\ge 3.11$.
2. **Settings Schema**: Validates that framework settings load without schema or type errors.
3. **API Keys**: Inspects presence of configured credentials for Google Gemini, OpenAI, Anthropic, and Cohere (masks values; issues a warning if absent).
4. **Local LLM Reachability**: Tests HTTP reachability of local Ollama/LocalAI endpoints (default: `http://localhost:11434/api/tags`), unless `--no-network` is specified.
5. **Filesystem Write Access**: Tests read/write/delete permissions in the working directory for SQLite database files and cache persistence.
6. **Resource & Byte Efficiency**: Samples active and peak memory allocation via `tracemalloc`.
7. **Optional Dependencies**: Detects whether optional packages (`fastapi`, `uvicorn`, and `mcp`) are installed.

### Documented Limits & Operational Boundaries

The following operational constraints and failure modes are documented in the repository and the [Production Troubleshooting Runbook](https://github.com/buhozurdo/ai-rag-common-framework/wiki/en-05-02-troubleshooting-and-production-runbook):

- **SQLite Write Concurrency**: SQLite serializes write operations. Under concurrent write spikes, transactions may raise `sqlite3.OperationalError: database is locked`. The embedded `SQLiteVectorStore` configures WAL mode, but high-concurrency multi-writer environments should increase `busy_timeout` or use `PostgresVectorStore`.
- **SSRF Restrictions**: The framework enforces Server-Side Request Forgery protection (`validate_provider_base_url`), blocking cloud metadata IP addresses (`169.254.169.254`, `metadata.google.internal`) and link-local ranges (`169.254.0.0/16`, `fe80::/10`).
- **Structured Output Schema Drift**: If an upstream model returns non-conforming JSON or conversational wrapping, a `StructuredOutputError` occurs. Lowering temperature (e.g., `temperature=0.0`) and using flat Pydantic models minimizes schema divergence.
- **Provider Rate Limits**: Upstream provider quotas (HTTP 429) raise `RateLimitError`. Use `FallbackLLMClient` to register secondary candidates and enable `SemanticCache` to avoid duplicate upstream requests.
- **Optional Feature Isolation**: Modules depending on FastAPI, Uvicorn, MCP, or PostgreSQL require their respective optional extras (`[api]`, `[mcp]`, `[rag]`). Importing them without those dependencies raises explicit `ImportError` or `RuntimeError` messages.

---

## Core Architecture & Features

| Pillar | Highlights |
|---|---|
| **Unified LLM & Resilience** | Async clients for Gemini, OpenAI, Anthropic, Ollama, DeepSeek, Groq, and vLLM; `FallbackLLMClient` with circuit breaking; SSE streaming (`complete_stream()`); `SemanticCache`; Pydantic structured outputs. |
| **RAG & Vector Storage** | `RAGEngine`; `PostgresVectorStore` (`pgvector` HNSW/IVFFlat, JSONB `@>`, FTS); embedded `SQLiteVectorStore` (SQLite + FTS5); `InMemoryVectorStore` (NumPy BLAS GEMV); Okapi BM25 + Reciprocal Rank Fusion; `MultiQueryStrategy` & `HyDEStrategy`; local & Cohere rerankers. |
| **Agents & Workflows** | `ReActAgent`, `AgentSupervisor` with shared `AgentBus`, `StateGraph` cyclic/acyclic workflows with `SQLiteCheckpointSaver`, `ConversationBufferMemory`, `VectorMemory`, and Human-in-the-Loop (HITL) approval hooks. |
| **Tooling & MCP 2.x** | Universal `@tool` decorator with Pydantic JSON schema generation, `FrameworkMCPServer` and `FrameworkMCPClient` (stdio & SSE), and single-line `as_tool()` export. |
| **Security & Guardrails** | Sandboxed `CodeInterpreter` subprocesses, `PromptGuardrail` injection detection, `PIISanitizer` redaction, SSRF URL validation, and path-traversal guards. |
| **Observability & Eval** | `TokenCostTracker`, zero-dependency `PrometheusRegistry` (`/metrics`), W3C `traceparent` spans, `RAGTriadEvaluator`, and `HallucinationDetector`. |
| **Developer CLI** | `ai-rag` / `rag-mcp` with `doctor`, interactive `repl`, `init` project scaffolding, and `run-mcp`. |

---

## Installation & Extras

Install the core package from [PyPI](https://pypi.org/project/ai-rag-common-framework/):

```bash
pip install ai-rag-common-framework
```

Or install the specific feature bundles required for your deployment:

| Extra | Command | Includes |
|---|---|---|
| **API Gateway** | `pip install "ai-rag-common-framework[api]"` | `fastapi>=0.115.0`, `uvicorn>=0.30.0` |
| **MCP 2.x** | `pip install "ai-rag-common-framework[mcp]"` | `mcp>=1.0.0` |
| **Vector / Postgres** | `pip install "ai-rag-common-framework[rag]"` | `pgvector>=0.3.0`, `asyncpg>=0.29.0`, `numpy>=1.26.0` |
| **Testing** | `pip install "ai-rag-common-framework[test]"` | `pytest>=8.0.0`, `pytest-asyncio>=0.24.0`, `pytest-cov>=5.0.0`, `numpy>=1.26.0` |
| **All Features** | `pip install "ai-rag-common-framework[all]"` | Installs `[mcp,api,rag,test]` |
| **Development** | `pip install "ai-rag-common-framework[dev]"` | Alias for `[all]` |

---

## Quick Configuration

Create a `.env` file in your project root (see `.env.example`):

```env
FRAMEWORK_ENV=development
LOG_LEVEL=INFO

# Default LLM Provider (gemini, openai, anthropic, ollama, deepseek, groq, vllm)
DEFAULT_LLM_PROVIDER=gemini
DEFAULT_LLM_MODEL=gemini-2.5-flash

# API Keys
GEMINI_API_KEY=your_gemini_api_key
OPENAI_API_KEY=your_openai_api_key
ANTHROPIC_API_KEY=your_anthropic_api_key
```

---

## Usage Examples

### 1. Unified LLM with Structured Outputs & Fallbacks

```python
import asyncio
from pydantic import BaseModel, Field
from common_framework import (
    LLMFactory,
    FallbackLLMClient,
    ChatMessage,
    Role,
)

class ArticleSummary(BaseModel):
    title: str
    key_points: list[str] = Field(description="3-5 bullet points")
    sentiment: str = Field(description="positive, neutral, or negative")

async def main() -> None:
    primary = LLMFactory.create("openai", model="gpt-4o-mini")
    backup = LLMFactory.create("gemini", model="gemini-2.5-flash")
    client = FallbackLLMClient(clients=[primary, backup])

    messages = [
        ChatMessage(
            role=Role.USER,
            content="Summarize: AI RAG Common Framework delivers modular RAG, MCP tools, and multi-agent workflows.",
        )
    ]

    result: ArticleSummary = await client.structured_complete(
        messages=messages,
        response_model=ArticleSummary,
    )
    print(result.title, result.key_points, result.sentiment)

if __name__ == "__main__":
    asyncio.run(main())
```

### 2. Embedded SQLite Vector Store with FTS5 Hybrid Search

```python
import asyncio
from common_framework import RAGEngine, SQLiteVectorStore

async def main() -> None:
    # Single-file ACID vector store with FTS5 BM25 keyword index
    vector_store = SQLiteVectorStore(db_path="knowledge.db")
    engine = RAGEngine(vector_store=vector_store)

    await engine.ingest_texts([
        "Authentication is handled via Bearer JWT tokens in the HTTP Authorization header.",
        "Rate limits are enforced using an in-memory token bucket algorithm with 60 req/min.",
        "Database backups execute nightly at 03:00 UTC to an isolated S3 bucket.",
    ])

    response = await engine.query(
        "How is user authentication implemented?",
        mode="hybrid",
        top_k=2,
    )
    print(response.answer)

if __name__ == "__main__":
    asyncio.run(main())
```

### 3. Stateful Workflow Orchestration (`StateGraph`)

```python
import asyncio
from common_framework import END, START, StateGraph

def fetch_data(state: dict) -> dict:
    return {"raw_data": f"Processed: {state['query']}"}

def analyze_risk(state: dict) -> dict:
    return {"risk_score": 85}

def router(state: dict) -> str:
    return "high_risk" if state["risk_score"] > 50 else "low_risk"

def flag_review(state: dict) -> dict:
    return {"status": "Escalated for manual compliance review"}

def auto_approve(state: dict) -> dict:
    return {"status": "Auto-approved"}

async def main() -> None:
    graph = (
        StateGraph()
        .add_node("fetch", fetch_data)
        .add_node("analyze", analyze_risk)
        .add_node("flag_review", flag_review)
        .add_node("auto_approve", auto_approve)
        .add_edge(START, "fetch")
        .add_edge("fetch", "analyze")
        .add_conditional_edges("analyze", router, {
            "high_risk": "flag_review",
            "low_risk": "auto_approve",
        })
        .add_edge("flag_review", END)
        .add_edge("auto_approve", END)
    )

    result = await graph.run({"query": "Audit Q3 numbers"})
    print(result.state)

if __name__ == "__main__":
    asyncio.run(main())
```

### 4. Sandboxed Python Code Interpreter

```python
import asyncio
from common_framework import CodeInterpreter

async def main() -> None:
    interpreter = CodeInterpreter(timeout=5.0)
    result = await interpreter.run(
        "import statistics\n"
        "data = [10.2, 14.5, 18.9, 22.1, 35.6]\n"
        "print(f'Mean: {statistics.mean(data):.2f}, Stdev: {statistics.stdev(data):.2f}')"
    )
    print(result.stdout)

if __name__ == "__main__":
    asyncio.run(main())
```

### 5. FastAPI Microservice with RAG & Authenticated MCP

```python
from common_framework import RAGEngine, create_app, create_mcp_server

rag = RAGEngine()
mcp = create_mcp_server(name="gateway-mcp")

@mcp.tool(name="status", description="Get cluster health status")
def get_status() -> dict[str, str]:
    return {"cluster": "us-east-1", "health": "green"}

app = create_app(
    title="AI Knowledge Gateway",
    enable_rag_routes=True,
    rag_engine=rag,
    mcp_server=mcp,
    mcp_prefix="/mcp",
    mcp_api_key="secret-token",
)

# Run with: uvicorn main:app --host 0.0.0.0 --port 8000
```

### 6. Command-Line Interface (`ai-rag`)

```bash
ai-rag doctor                          # Check environment, API keys, and services
ai-rag doctor --json                   # Machine-readable diagnostics for CI/CD
ai-rag repl                            # Launch interactive playground
ai-rag init --dir ./my_ai_service      # Scaffold a starter microservice
ai-rag run-mcp --transport stdio       # Run standalone MCP server (stdio or sse)
ai-rag version                         # Print installed package version
```

---

## Development & Testing

To set up a local development environment and run the test suite:

```bash
git clone https://github.com/buhozurdo/ai-rag-common-framework.git
cd ai-rag-common-framework
pip install -e ".[dev]"

# Run tests
python -m pytest tests/ -v

# Run tests with coverage
python -m pytest tests/ --cov=common_framework
```

### Contributing & Reporting Issues
- **Bug Reports & Feature Requests**: Submit an issue with clear reproduction steps at [GitHub Issues](https://github.com/buhozurdo/ai-rag-common-framework/issues).
- **Proposing Code Changes**: Fork the repository, create a descriptive branch, ensure tests pass, and open a Pull Request at [GitHub Pull Requests](https://github.com/buhozurdo/ai-rag-common-framework/pulls).
- **Community & Governance**: The project uses standard GitHub collaboration workflows. No informal chat rooms, response SLAs, or private support tiers are maintained.

---

## Next Steps & Documentation

1. **Run the demo**: Execute `python examples/basic/simple_rag_demo.py` to see the in-memory RAG pipeline and MCP tool generator in action.
2. **Validate your environment**: Run `ai-rag doctor` to check your configuration and optional dependencies.
3. **Explore documentation & roadmap**:
   - **[GitHub Wiki](https://github.com/buhozurdo/ai-rag-common-framework/wiki)** — Comprehensive guides in [English](https://github.com/buhozurdo/ai-rag-common-framework/wiki/en-Home) and [Español](https://github.com/buhozurdo/ai-rag-common-framework/wiki/es-Home).
   - **[API Cheat Sheet](https://github.com/buhozurdo/ai-rag-common-framework/wiki/en-API-CHEATSHEET)** — Quick syntax reference for core classes and functions.
   - **[Changelog](CHANGELOG.md)** — Release history and migration notes.
   - **[Roadmap](ROADMAP.md)** — Release train model and milestone plans.

---

## License

This project is licensed under the [MIT License](LICENSE).
