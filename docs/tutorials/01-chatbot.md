# Tutorial 1: Build a chatbot with memory and tools

You will build a conversational agent that remembers earlier turns, calls a tool, and stops when it has a final answer. It uses the ReAct loop from `common_framework.agents`.

**You need:** Python 3.11+ and one provider key (`GEMINI_API_KEY`, `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`) or a local Ollama server.

## 1. Install and configure

```bash
pip install "ai-rag-common-framework[api]"
```

Create a `.env` file next to your script:

```bash
FRAMEWORK_ENV=development
DEFAULT_LLM_PROVIDER=gemini
DEFAULT_LLM_MODEL=gemini-2.5-flash
GEMINI_API_KEY=your-key-here
```

## 2. Define a tool

Tools are plain functions decorated with `@tool`. Type hints become the argument schema the model sees.

```python
from common_framework import tool

@tool(name="word_count", description="Counts the words in a piece of text.")
def word_count(text: str) -> dict[str, int]:
    return {"words": len(text.split())}
```

## 3. Create the agent with memory

```python
import asyncio
from common_framework import ConversationBufferMemory, LLMFactory, ReActAgent, global_tool_registry

async def main() -> None:
    llm = LLMFactory.create()  # reads DEFAULT_LLM_PROVIDER and the matching API key
    memory = ConversationBufferMemory(max_messages=20)  # keep the last 20 messages

    agent = ReActAgent(
        llm_client=llm,
        tools=global_tool_registry,
        memory=memory,
        max_iterations=6,
        system_prompt="You are a concise assistant. Use tools when they help.",
    )

    first = await agent.run("My name is Ana. How many words are in 'the quick brown fox'?")
    print(first.output, f"(steps: {len(first.steps)})")

    # The second turn sees the first one through memory.
    second = await agent.run("What is my name?")
    print(second.output)

asyncio.run(main())
```

Each `AgentResponse` has `output`, `steps` (the thought, action and observation trace), `iterations`, `success` and `token_usage`. Check `success` before you trust `output`. It is `False` when the loop hit `max_iterations` without a final answer.

## 4. Gate sensitive tools with approval

Set `requires_approval=True` on a tool, or pass an approval hook, when a tool has side effects such as sending email or writing files. The agent pauses and calls your hook before it runs the tool. Use `CallableApprovalHook` for a simple function hook, or `QueueApprovalHook` when a person approves from another process.

## 5. Stream or expose it over HTTP

For a web chat, wrap the agent in a route. The framework's `create_app` already provides health checks and exception mapping:

```python
from common_framework import create_app
from fastapi import Body

app = create_app(title="Chatbot")

@app.post("/chat")
async def chat(message: str = Body(..., embed=True)) -> dict:
    result = await agent.run(message)  # reuse the agent from step 3
    return {"answer": result.output, "success": result.success}
```

Run it with `ai-rag run-server --app main:app --reload` and call `POST /chat`.

## Troubleshooting

| Symptom | Likely cause |
|---|---|
| `success` is `False` | The model did not reach a final answer in `max_iterations`. Raise the limit or simplify the task. |
| Memory ignored between turns | Use the same `memory` instance for every `run` call. |
| Provider error on the first call | The key for `DEFAULT_LLM_PROVIDER` is missing or invalid. Run `ai-rag doctor`. |
