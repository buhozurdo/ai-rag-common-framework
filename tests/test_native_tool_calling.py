"""Tests for native provider function calling (OpenAI, Gemini, Anthropic) and ReActAgent integration (FEAT-49)."""

from __future__ import annotations

import json
from typing import Any, Optional
import httpx
import pytest

from common_framework import ToolCall
from common_framework.agents.hitl import ApprovalRequest, ApprovalResponse, CallableApprovalHook
from common_framework.agents.react import ReActAgent
from common_framework.core.config import Settings
from common_framework.core.llm import (
    AnthropicClient,
    BaseLLMClient,
    ChatMessage,
    ChatResponse,
    GeminiClient,
    OpenAICompatibleClient,
    Role,
    TokenUsage,
)
from common_framework.tools.base import tool
from common_framework.tools.registry import ToolRegistry


def _mock_transport(captured: list[dict[str, Any]], response_body: dict[str, Any]) -> httpx.AsyncClient:
    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, json=response_body)

    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


@pytest.mark.asyncio
async def test_openai_and_gemini_native_tool_calls_roundtrip():
    captured: list[dict[str, Any]] = []
    http_client = _mock_transport(
        captured,
        {
            "model": "gemini-2.5-flash",
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": None,
                        "tool_calls": [
                            {
                                "id": "call_abc",
                                "type": "function",
                                "function": {
                                    "name": "get_weather",
                                    "arguments": '{"city": "Madrid"}',
                                },
                            }
                        ],
                    }
                }
            ],
            "usage": {"prompt_tokens": 12, "completion_tokens": 8, "total_tokens": 20},
        },
    )

    client = GeminiClient(api_key="test-key", settings=Settings(), client=http_client)
    tools = [
        {
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather for a city",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}}},
            },
        }
    ]
    messages = [
        ChatMessage(role=Role.USER, content="Weather in Madrid?"),
        ChatMessage(
            role=Role.ASSISTANT,
            content="",
            tool_calls=[ToolCall(id="call_prev", name="get_weather", arguments={"city": "Rome"})],
        ),
        ChatMessage(role=Role.TOOL, content="Sunny 24C", tool_call_id="call_prev", name="get_weather"),
    ]

    resp = await client.complete(messages, tools=tools, tool_choice="auto")
    await http_client.aclose()

    assert len(resp.tool_calls) == 1
    assert resp.tool_calls[0].id == "call_abc"
    assert resp.tool_calls[0].name == "get_weather"
    assert resp.tool_calls[0].arguments == {"city": "Madrid"}

    sent = captured[0]
    assert sent["tools"] == tools
    assert sent["tool_choice"] == "auto"
    assert sent["messages"][1]["content"] is None
    assert sent["messages"][1]["tool_calls"][0]["function"]["name"] == "get_weather"
    assert sent["messages"][2]["role"] == "tool"
    assert sent["messages"][2]["tool_call_id"] == "call_prev"


@pytest.mark.asyncio
async def test_anthropic_native_tool_calls_conversion_and_parsing():
    captured: list[dict[str, Any]] = []
    http_client = _mock_transport(
        captured,
        {
            "model": "claude-3-5-sonnet-latest",
            "content": [
                {"type": "text", "text": "Checking calculator."},
                {
                    "type": "tool_use",
                    "id": "toolu_01",
                    "name": "calculator",
                    "input": {"expression": "6 * 7"},
                },
            ],
            "usage": {"input_tokens": 15, "output_tokens": 10},
        },
    )

    client = AnthropicClient(api_key="test-key", settings=Settings(), client=http_client)
    tools = [
        {
            "type": "function",
            "function": {
                "name": "calculator",
                "description": "Evaluate math",
                "parameters": {"type": "object", "properties": {"expression": {"type": "string"}}},
            },
        }
    ]
    messages = [
        ChatMessage(role=Role.SYSTEM, content="Be concise."),
        ChatMessage(role=Role.USER, content="What is 6 * 7?"),
        ChatMessage(
            role=Role.ASSISTANT,
            content="Let me check.",
            tool_calls=[ToolCall(id="toolu_00", name="calculator", arguments={"expression": "1 + 1"})],
        ),
        ChatMessage(role=Role.TOOL, content="2", tool_call_id="toolu_00", name="calculator"),
    ]

    resp = await client.complete(messages, tools=tools, tool_choice="required")
    await http_client.aclose()

    assert resp.content == "Checking calculator."
    assert len(resp.tool_calls) == 1
    assert resp.tool_calls[0].id == "toolu_01"
    assert resp.tool_calls[0].name == "calculator"
    assert resp.tool_calls[0].arguments == {"expression": "6 * 7"}

    sent = captured[0]
    assert sent["system"] == "Be concise."
    assert sent["tools"][0]["name"] == "calculator"
    assert "input_schema" in sent["tools"][0]
    assert sent["tool_choice"] == {"type": "any"}
    assert sent["messages"][1]["role"] == "assistant"
    assert sent["messages"][1]["content"][1]["type"] == "tool_use"
    assert sent["messages"][2] == {
        "role": "user",
        "content": [{"type": "tool_result", "tool_use_id": "toolu_00", "content": "2"}],
    }


class _NativeToolMockLLM(BaseLLMClient):
    """Mock LLM returning scripted ChatResponse objects (with optional tool_calls)."""

    def __init__(self, responses: list[ChatResponse]) -> None:
        super().__init__()
        self._responses = list(responses)
        self.recorded_calls: list[tuple[list[ChatMessage], dict[str, Any]]] = []

    async def complete(
        self,
        messages: list[ChatMessage],
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        **kwargs: Any,
    ) -> ChatResponse:
        self.recorded_calls.append((messages, kwargs))
        return self._responses.pop(0)

    async def structured_complete(self, *args: Any, **kwargs: Any) -> Any:
        raise NotImplementedError()

    async def complete_stream(self, *args: Any, **kwargs: Any):
        raise NotImplementedError()


@tool(name="add_nums", description="Add two integers.")
def _add_nums(a: int, b: int) -> int:
    return a + b


@tool(name="purge_cache", description="Purge cache.", requires_approval=True)
def _purge_cache(scope: str) -> str:
    return f"purged:{scope}"


@pytest.mark.asyncio
async def test_react_agent_native_tool_calling_and_hitl():
    llm = _NativeToolMockLLM(
        [
            ChatResponse(
                content="",
                model="gpt-4o",
                tool_calls=[
                    ToolCall(id="c1", name="add_nums", arguments={"a": 2, "b": 3}),
                    ToolCall(id="c2", name="purge_cache", arguments={"scope": "all"}),
                ],
                usage=TokenUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
            ),
            ChatResponse(
                content="Sum is 5, and cache purge was rejected.",
                model="gpt-4o",
                usage=TokenUsage(prompt_tokens=20, completion_tokens=10, total_tokens=30),
            ),
        ]
    )

    registry = ToolRegistry()
    registry.register(_add_nums)
    registry.register(_purge_cache)

    agent = ReActAgent(
        llm_client=llm,
        tools=registry,
        approval_hook=CallableApprovalHook(lambda req: ApprovalResponse.reject("Not allowed")),
    )

    result = await agent.run("Add 2 and 3, then purge cache.")

    assert result.success is True
    assert result.output == "Sum is 5, and cache purge was rejected."
    assert len(result.steps) == 2
    assert result.steps[0].action == "add_nums"
    assert result.steps[0].observation == "5"
    assert result.steps[1].action == "purge_cache"
    assert "Execution blocked" in result.steps[1].observation
    assert result.token_usage.total_tokens == 45

    # Verify native tool schemas were passed and tool messages were sent on turn 2
    _, first_kwargs = llm.recorded_calls[0]
    assert len(first_kwargs["tools"]) == 2
    second_msgs, _ = llm.recorded_calls[1]
    tool_msgs = [m for m in second_msgs if m.role == Role.TOOL]
    assert [m.tool_call_id for m in tool_msgs] == ["c1", "c2"]
    assert tool_msgs[0].content == "5"


@pytest.mark.asyncio
async def test_react_agent_native_tool_calling_disabled():
    llm = _NativeToolMockLLM(
        [
            ChatResponse(
                content="Thought: Done.\nFinal Answer: Textual only.",
                model="mock",
            )
        ]
    )
    registry = ToolRegistry()
    registry.register(_add_nums)

    agent = ReActAgent(llm_client=llm, tools=registry, native_tool_calling=False)
    result = await agent.run("Say hi")

    assert result.success is True
    assert result.output == "Textual only."
    _, first_kwargs = llm.recorded_calls[0]
    assert "tools" not in first_kwargs
