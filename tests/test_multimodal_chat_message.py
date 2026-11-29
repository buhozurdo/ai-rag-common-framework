"""Tests for multimodal ChatMessage schema with ContentBlock (FEAT-50)."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest
from pydantic import BaseModel, ValidationError

from common_framework import ContentBlock as TopLevelContentBlock
from common_framework.core import ContentBlock as CoreContentBlock
from common_framework.core.cache import CachedLLMClient, SemanticCache
from common_framework.core.config import Settings
from common_framework.core.llm import (
    AnthropicClient,
    ChatMessage,
    ContentBlock,
    GeminiClient,
    OpenAICompatibleClient,
    Role,
    ToolCall,
)


def _mock_transport(captured: list[dict[str, Any]], response_body: dict[str, Any]) -> httpx.AsyncClient:
    def handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, json=response_body)

    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


def test_content_block_exports_and_validation():
    assert TopLevelContentBlock is ContentBlock
    assert CoreContentBlock is ContentBlock

    text_block = ContentBlock(type="text", text="Hello")
    url_block = ContentBlock(type="image_url", url="https://example.com/cat.png", detail="high")
    b64_block = ContentBlock(type="base64_image", data="YWJj", media_type="image/jpeg")

    msg = ChatMessage(role=Role.USER, content=[text_block, url_block, b64_block])
    assert msg.text_content() == "Hello"
    assert isinstance(msg.content, list)

    # Dict coercion via Pydantic
    coerced = ChatMessage(
        role="user",
        content=[{"type": "text", "text": "Line 1"}, {"type": "text", "text": "Line 2"}],
    )
    assert coerced.text_content() == "Line 1\nLine 2"
    assert all(isinstance(b, ContentBlock) for b in coerced.content)

    # Validation errors for missing required fields
    with pytest.raises(ValidationError):
        ContentBlock(type="text")
    with pytest.raises(ValidationError):
        ContentBlock(type="image_url", url="")
    with pytest.raises(ValidationError):
        ContentBlock(type="base64_image", data="")
    with pytest.raises(ValidationError):
        ContentBlock(type="base64_image", data="YWJj", media_type="")


def test_chat_message_to_dict_backward_compatibility_and_multimodal():
    plain = ChatMessage(role=Role.USER, content="plain text")
    assert plain.to_dict() == {"role": "user", "content": "plain text"}
    assert plain.text_content() == "plain text"

    tool_msg = ChatMessage(
        role=Role.ASSISTANT,
        content="",
        tool_calls=[ToolCall(id="c1", name="fn", arguments={"x": 1})],
    )
    assert tool_msg.to_dict()["content"] is None

    multimodal = ChatMessage(
        role=Role.USER,
        content=[
            ContentBlock(type="text", text="Inspect these:"),
            ContentBlock(type="image_url", url="https://example.com/a.png", detail="low"),
            ContentBlock(type="base64_image", data="AQID", media_type="image/webp"),
            ContentBlock(type="base64_image", data="data:image/gif;base64,R0lGODlh", detail="auto"),
        ],
    )
    assert multimodal.to_dict() == {
        "role": "user",
        "content": [
            {"type": "text", "text": "Inspect these:"},
            {"type": "image_url", "image_url": {"url": "https://example.com/a.png", "detail": "low"}},
            {"type": "image_url", "image_url": {"url": "data:image/webp;base64,AQID"}},
            {"type": "image_url", "image_url": {"url": "data:image/gif;base64,R0lGODlh", "detail": "auto"}},
        ],
    }


@pytest.mark.asyncio
async def test_openai_and_gemini_multimodal_complete_and_structured():
    captured: list[dict[str, Any]] = []
    http_client = _mock_transport(
        captured,
        {
            "model": "gemini-2.5-flash",
            "choices": [{"message": {"role": "assistant", "content": '{"label": "cat", "count": 1}'}}],
            "usage": {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110},
        },
    )

    class VisionTag(BaseModel):
        label: str
        count: int

    client = GeminiClient(api_key="test-key", settings=Settings(), client=http_client)
    messages = [
        ChatMessage(
            role=Role.USER,
            content=[
                ContentBlock(type="text", text="Count objects."),
                ContentBlock(type="image_url", url="https://example.com/cat.jpg", detail="high"),
            ],
        )
    ]

    result = await client.structured_complete(messages, response_model=VisionTag)
    await http_client.aclose()

    assert result == VisionTag(label="cat", count=1)
    sent_msgs = captured[0]["messages"]
    assert sent_msgs[0]["role"] == "system"
    assert sent_msgs[1] == {
        "role": "user",
        "content": [
            {"type": "text", "text": "Count objects."},
            {"type": "image_url", "image_url": {"url": "https://example.com/cat.jpg", "detail": "high"}},
        ],
    }


@pytest.mark.asyncio
async def test_anthropic_multimodal_serialization():
    captured: list[dict[str, Any]] = []
    http_client = _mock_transport(
        captured,
        {
            "model": "claude-3-5-sonnet-latest",
            "content": [{"type": "text", "text": "It is a red square."}],
            "usage": {"input_tokens": 50, "output_tokens": 8},
        },
    )

    client = AnthropicClient(api_key="test-key", settings=Settings(), client=http_client)
    messages = [
        ChatMessage(role=Role.SYSTEM, content=[ContentBlock(type="text", text="Be accurate.")]),
        ChatMessage(
            role=Role.USER,
            content=[
                ContentBlock(type="text", text="Describe:"),
                ContentBlock(type="image_url", url="https://example.com/img.png"),
                ContentBlock(type="base64_image", data="data:image/jpeg;base64,/9j/4AAQ"),
            ],
        ),
        ChatMessage(
            role=Role.ASSISTANT,
            content=[ContentBlock(type="text", text="Checking tool")],
            tool_calls=[ToolCall(id="t1", name="ocr", arguments={"page": 1})],
        ),
        ChatMessage(
            role=Role.TOOL,
            tool_call_id="t1",
            content=[ContentBlock(type="text", text="RED")],
        ),
    ]

    resp = await client.complete(messages)
    await http_client.aclose()

    assert resp.content == "It is a red square."
    sent = captured[0]
    assert sent["system"] == "Be accurate."
    assert sent["messages"][0] == {
        "role": "user",
        "content": [
            {"type": "text", "text": "Describe:"},
            {"type": "image", "source": {"type": "url", "url": "https://example.com/img.png"}},
            {
                "type": "image",
                "source": {"type": "base64", "media_type": "image/jpeg", "data": "/9j/4AAQ"},
            },
        ],
    }
    assert sent["messages"][1] == {
        "role": "assistant",
        "content": [
            {"type": "text", "text": "Checking tool"},
            {"type": "tool_use", "id": "t1", "name": "ocr", "input": {"page": 1}},
        ],
    }
    assert sent["messages"][2] == {
        "role": "user",
        "content": [
            {"type": "tool_result", "tool_use_id": "t1", "content": [{"type": "text", "text": "RED"}]}
        ],
    }


@pytest.mark.asyncio
async def test_cached_llm_client_handles_multimodal_without_collision():
    call_count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        return httpx.Response(
            200,
            json={
                "model": "gpt-4o",
                "choices": [{"message": {"role": "assistant", "content": f"answer-{call_count}"}}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 2, "total_tokens": 7},
            },
        )

    http_client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    base = OpenAICompatibleClient(api_key="test-key", settings=Settings(), client=http_client)
    cached = CachedLLMClient(client=base, cache=SemanticCache())

    msg_a = [
        ChatMessage(role=Role.SYSTEM, content=[ContentBlock(type="text", text="Vision assistant")]),
        ChatMessage(
            role=Role.USER,
            content=[
                ContentBlock(type="text", text="What is this?"),
                ContentBlock(type="image_url", url="https://example.com/one.png"),
            ],
        ),
    ]
    msg_b = [
        ChatMessage(role=Role.SYSTEM, content=[ContentBlock(type="text", text="Vision assistant")]),
        ChatMessage(
            role=Role.USER,
            content=[
                ContentBlock(type="text", text="What is this?"),
                ContentBlock(type="image_url", url="https://example.com/two.png"),
            ],
        ),
    ]

    r1 = await cached.complete(msg_a)
    r1_hit = await cached.complete(msg_a)
    r2 = await cached.complete(msg_b)
    await http_client.aclose()

    assert r1.content == "answer-1"
    assert r1_hit.content == "answer-1"
    assert "(cached)" in r1_hit.model
    assert r2.content == "answer-2"
    assert call_count == 2
