import json
from collections.abc import AsyncIterator

import httpx
import pytest
import pytest_asyncio

from app import main
from app.gateway.router import GatewayRouter
from app.schemas import (
    ChatCompletionChoice,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatCompletionResponseMessage,
    ChatCompletionToolCall,
    ChatCompletionUsage,
)
from tests.fakes import FakeProvider, FakeRedis

GatewayClientFixture = tuple[
    httpx.AsyncClient,
    dict[str, FakeProvider],
    FakeRedis,
]


def _completion(
    *,
    content: str | None = "hello",
    tool_calls: list[ChatCompletionToolCall] | None = None,
) -> ChatCompletionResponse:
    return ChatCompletionResponse(
        id="chatcmpl-test",
        created=1,
        model="fake-model",
        choices=[
            ChatCompletionChoice(
                index=0,
                message=ChatCompletionResponseMessage(
                    content=content,
                    tool_calls=tool_calls,
                ),
                finish_reason="tool_calls" if tool_calls else "stop",
            )
        ],
        usage=ChatCompletionUsage(
            prompt_tokens=2,
            completion_tokens=1,
            total_tokens=3,
        ),
    )


@pytest_asyncio.fixture
async def gateway_client(
    monkeypatch: pytest.MonkeyPatch,
) -> AsyncIterator[GatewayClientFixture]:
    tool_call = ChatCompletionToolCall(
        id="call-test",
        type="function",
        function={"name": "lookup_order", "arguments": '{"order_id":"123"}'},
    )
    chunk = {
        "id": "chatcmpl-test",
        "object": "chat.completion.chunk",
        "choices": [
            {
                "index": 0,
                "delta": {
                    "tool_calls": [
                        {
                            "index": 0,
                            "id": "call-test",
                            "type": "function",
                            "function": {
                                "name": "lookup_order",
                                "arguments": '{"order_id":"123"}',
                            },
                        }
                    ]
                },
                "finish_reason": None,
            }
        ],
    }
    providers = {
        name: FakeProvider(
            name,
            _completion(
                content=None if name == "gemini" else "hello",
                tool_calls=[tool_call] if name == "gemini" else None,
            ),
            stream_chunks=[chunk],
        )
        for name in ("groq", "gemini")
    }
    fake_redis = FakeRedis()
    monkeypatch.setattr(
        main.app.state,
        "gateway_router",
        GatewayRouter(providers, fake_redis),
        raising=False,
    )

    transport = httpx.ASGITransport(app=main.app)
    try:
        async with httpx.AsyncClient(
            transport=transport, base_url="http://test"
        ) as client:
            yield client, providers, fake_redis
    finally:
        for provider in providers.values():
            await provider.aclose()


@pytest.mark.asyncio
async def test_normal_completion(gateway_client: GatewayClientFixture) -> None:
    client, providers, _ = gateway_client
    response = await client.post(
        "/v1/chat/completions",
        json={"model": "auto", "messages": [{"role": "user", "content": "Hi"}]},
    )

    assert response.status_code == 200
    assert response.json()["choices"][0]["message"]["content"] == "hello"
    assert response.headers["x-tomato-provider"] == "groq"
    assert response.headers["x-tomato-fallback"] == "false"
    assert providers["groq"].request_models == ["openai/gpt-oss-20b"]


@pytest.mark.asyncio
async def test_streaming_response_is_sse(
    gateway_client: GatewayClientFixture,
) -> None:
    client, _, _ = gateway_client
    response = await client.post(
        "/v1/chat/completions",
        json={
            "model": "auto",
            "messages": [{"role": "user", "content": "Hi"}],
            "stream": True,
        },
    )

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    chunks = [
        json.loads(line.removeprefix("data: "))
        for line in response.text.splitlines()
        if line.startswith("data: {")
    ]
    assert chunks[0]["choices"][0]["delta"]["tool_calls"][0]["function"]["name"] == (
        "lookup_order"
    )
    assert "data: [DONE]" in response.text


@pytest.mark.asyncio
async def test_tool_calls_are_passed_through(
    gateway_client: GatewayClientFixture,
) -> None:
    client, providers, _ = gateway_client
    response = await client.post(
        "/v1/chat/completions",
        json={"model": "auto", "messages": [{"role": "user", "content": "Lookup"}]},
        headers={"X-Tomato-Policy": "best_quality"},
    )

    assert response.status_code == 200
    assert response.json()["choices"][0]["message"]["tool_calls"][0]["function"] == {
        "name": "lookup_order",
        "arguments": '{"order_id":"123"}',
    }
    assert providers["gemini"].complete_calls == 1


@pytest.mark.asyncio
async def test_chaos_failure_falls_back_to_gemini(
    gateway_client: GatewayClientFixture,
) -> None:
    client, providers, fake_redis = gateway_client
    response = await client.post(
        "/v1/chat/completions",
        json={"model": "auto", "messages": [{"role": "user", "content": "Hi"}]},
        headers={
            "X-Tomato-Policy": "cheapest",
            "X-Tomato-Chaos": "fail-provider=groq",
        },
    )

    assert response.status_code == 200
    assert response.headers["x-tomato-provider"] == "gemini"
    assert response.headers["x-tomato-fallback"] == "true"
    assert providers["groq"].complete_calls == 0
    assert providers["gemini"].complete_calls == 1
    assert providers["gemini"].request_models == ["gemini-3.8-flash"]
    assert fake_redis.values["cb:fail:groq"] == 2
