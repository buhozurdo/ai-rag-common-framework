# AI RAG Common Framework — Developer Docs

A lightweight, modular foundation for RAG systems, MCP servers and AI microservices. It is built on Pydantic and httpx, and the core has no heavy dependencies. Optional extras add the API, MCP, PostgreSQL and NumPy features.

## Where to start

| If you want to… | Read |
|---|---|
| Understand how the pieces fit together | [Architecture](architecture.md) |
| Build a chat assistant with memory and tools | [Tutorial 1: Chatbot](tutorials/01-chatbot.md) |
| Expose tools to LLM clients over MCP | [Tutorial 2: MCP server](tutorials/02-mcp-server.md) |
| Index your documents and serve enterprise search | [Tutorial 3: Enterprise search](tutorials/03-enterprise-search.md) |
| Look up a class, method or endpoint | [API reference](api-reference.md) |
| Deploy the service | [Deployment](../README.md#deployment) |

## Install

```bash
pip install "ai-rag-common-framework[api,mcp]"        # chat, RAG routes, MCP
pip install "ai-rag-common-framework[all]"            # everything, including PostgreSQL and NumPy
```

## Five-minute check

This runs offline with the mock embedding provider and does not call a model:

```python
import asyncio
from common_framework import Document, InMemoryVectorStore, MockEmbeddingProvider, RAGEngine

async def main() -> None:
    engine = RAGEngine(vector_store=InMemoryVectorStore(), embedding_provider=MockEmbeddingProvider(dimension=32))
    await engine.ingest_documents([Document(content="The framework separates LLM, RAG and MCP layers.")])
    for hit in await engine.retrieve("What layers does the framework have?", top_k=1):
        print(round(hit.score, 3), hit.document.content)

asyncio.run(main())
```

To get a synthesized answer, configure a provider (`GEMINI_API_KEY`, `OPENAI_API_KEY`, `ANTHROPIC_API_KEY` or a local Ollama) and call `engine.query(...)`. See [Tutorial 3](tutorials/03-enterprise-search.md).
