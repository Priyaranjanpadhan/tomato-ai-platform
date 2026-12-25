import hashlib
import json
from collections.abc import AsyncIterator
from decimal import Decimal
from uuid import uuid4

import httpx
import pytest
import pytest_asyncio

from app import main
from app.config import Settings
from app.gateway.providers import (
    LOCAL_BENCHMARK_PROVIDER_NAME,
    LocalBenchmarkProvider,
)
from app.gateway.router import GatewayRouter
from app.schemas import (
    ChatCompletionChoice,
    ChatCompletionResponse,
    ChatCompletionResponseMessage,
    ChatCompletionToolCall,
    ChatCompletionUsage,
)
from tests.fakes import FakeGatewayPool, FakeProvider, FakeRedis

GatewayClientFixture = tuple[
    httpx.AsyncClient,
    dict[str, FakeProvider],
    FakeRedis,
]


def test_load_test_mock_provider_is_disabled_by_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("LOAD_TEST_MOCK_PROVIDER", raising=False)
    assert Settings(_env_file=None).LOAD_TEST_MOCK_PROVIDER is False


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
    api_key = "tmt_gateway_test_key"
    key_hash = hashlib.sha256(api_key.encode()).hexdigest()
    team_id = uuid4()
    fake_pool = FakeGatewayPool(
        {
            key_hash: {
                "id": team_id,
                "api_key_hash": key_hash,
                "rpm_limit": 60,
                "spent_inr": Decimal(0),
                "monthly_budget_inr": Decimal(1000),
                "used_tokens": 0,
                "monthly_token_limit": 100_000,
                "blocked_topics": [],
                "default_policy": "auto",
                "cache_similarity_threshold": 0.92,
                "cache_ttl_seconds": 3600,
            }
        }
    )

    async def fake_embedding(_text: str, _settings: object) -> list[float]:
        return [0.0] * 768

    async def fake_trace(
        _stream_name: str,
        _payload: dict[str, str | bytes | int | float],
    ) -> str:
        return "1-0"

    monkeypatch.setattr(main, "get_db_pool", lambda: fake_pool)
    monkeypatch.setattr(main, "get_redis", lambda: fake_redis)
    monkeypatch.setattr(main, "get_embedding", fake_embedding)
    monkeypatch.setattr(main, "push_trace_event", fake_trace)
    monkeypatch.setattr(
        main.app.state,
        "gateway_router",
        GatewayRouter(providers, fake_redis),
        raising=False,
    )

    transport = httpx.ASGITransport(app=main.app)
    try:
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://test",
            headers={"Authorization": f"Bearer {api_key}"},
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
async def test_load_test_mock_provider_requires_explicit_opt_in(
    gateway_client: GatewayClientFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, providers, _ = gateway_client
    monkeypatch.setattr(main.settings, "LOAD_TEST_MOCK_PROVIDER", False)

    response = await client.post(
        "/v1/chat/completions",
        json={
            "model": "auto",
            "messages": [{"role": "user", "content": "benchmark"}],
            "stream": True,
        },
        headers={"X-Tomato-Load-Test-Mock": "true"},
    )

    assert response.status_code == 403
    assert response.json()["detail"] == {"error": "load_test_mock_provider_disabled"}
    assert providers["groq"].stream_calls == 0
    assert providers["gemini"].stream_calls == 0


@pytest.mark.asyncio
async def test_load_test_mock_stream_bypasses_external_providers(
    gateway_client: GatewayClientFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, providers, _ = gateway_client
    monkeypatch.setattr(main.settings, "LOAD_TEST_MOCK_PROVIDER", True)
    mock_provider = LocalBenchmarkProvider()
    router: GatewayRouter = main.app.state.gateway_router
    router.providers[LOCAL_BENCHMARK_PROVIDER_NAME] = mock_provider

    try:
        response = await client.post(
            "/v1/chat/completions",
            json={
                "model": "auto",
                "messages": [{"role": "user", "content": "benchmark"}],
                "stream": True,
            },
            headers={"X-Tomato-Load-Test-Mock": "true"},
        )
    finally:
        await mock_provider.aclose()

    assert response.status_code == 200
    assert response.headers["x-tomato-provider"] == LOCAL_BENCHMARK_PROVIDER_NAME
    assert response.headers["x-tomato-fallback"] == "false"
    chunks = [
        json.loads(line.removeprefix("data: "))
        for line in response.text.splitlines()
        if line.startswith("data: {")
    ]
    streamed_content = "".join(
        choice["delta"].get("content", "")
        for chunk in chunks
        for choice in chunk.get("choices", [])
    )
    assert streamed_content == "Local benchmark response."
    assert "data: [DONE]" in response.text
    assert providers["groq"].stream_calls == 0
    assert providers["gemini"].stream_calls == 0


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
    assert providers["gemini"].request_models == ["gemini-3.5-flash-lite"]
    assert fake_redis.values["cb:fail:groq"] == 2
