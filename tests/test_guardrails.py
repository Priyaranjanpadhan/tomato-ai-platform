import asyncio
import hashlib
import json
from collections.abc import AsyncIterator
from decimal import Decimal
from typing import Any
from unittest.mock import AsyncMock
from uuid import uuid4

import httpx
import pytest
import pytest_asyncio
from fastapi import HTTPException

from app import main
from app.gateway.cache import semantic_cache_key
from app.gateway.guardrails import (
    check_blocked_topics,
    redact_messages,
    redact_pii,
    validate_json_response,
)
from app.gateway.router import GatewayRouter
from app.schemas import (
    ChatCompletionChoice,
    ChatCompletionMessage,
    ChatCompletionResponse,
    ChatCompletionResponseMessage,
    ChatCompletionUsage,
)
from tests.fakes import FakeGatewayPool, FakeProvider, FakeRedis

GuardrailGatewayFixture = tuple[
    httpx.AsyncClient,
    FakeProvider,
    FakeGatewayPool,
    list[dict[str, str | bytes | int | float]],
    dict[str, str],
]


def _completion(content: str) -> ChatCompletionResponse:
    return ChatCompletionResponse(
        id="chatcmpl-guardrail",
        created=1,
        model="fake-model",
        choices=[
            ChatCompletionChoice(
                index=0,
                message=ChatCompletionResponseMessage(content=content),
                finish_reason="stop",
            )
        ],
        usage=ChatCompletionUsage(
            prompt_tokens=4,
            completion_tokens=2,
            total_tokens=6,
        ),
    )


@pytest_asyncio.fixture
async def guardrail_gateway(
    monkeypatch: pytest.MonkeyPatch,
) -> AsyncIterator[GuardrailGatewayFixture]:
    api_keys = {"team_a": "tmt_team_a_key", "team_b": "tmt_team_b_key"}
    teams: dict[str, dict[str, Any]] = {}
    for name, api_key in api_keys.items():
        key_hash = hashlib.sha256(api_key.encode()).hexdigest()
        teams[key_hash] = {
            "id": uuid4(),
            "api_key_hash": key_hash,
            "rpm_limit": 1 if name == "team_a" else 60,
            "spent_inr": Decimal(0),
            "monthly_budget_inr": Decimal(100),
            "used_tokens": 0,
            "monthly_token_limit": 10_000,
            "blocked_topics": ["tax fraud"] if name == "team_a" else [],
            "default_policy": "auto",
            "cache_similarity_threshold": 0.92,
            "cache_ttl_seconds": 3600,
        }
    pool = FakeGatewayPool(teams)
    redis = FakeRedis()
    provider = FakeProvider("groq", _completion("provider response"))
    gateway_router = GatewayRouter({"groq": provider}, redis)
    trace_events: list[dict[str, str | bytes | int | float]] = []

    async def fake_embedding(_text: str, _settings: object) -> list[float]:
        return [1.0] + [0.0] * 767

    async def fake_trace(
        _stream_name: str,
        payload: dict[str, str | bytes | int | float],
    ) -> str:
        trace_events.append(payload)
        return "1-0"

    monkeypatch.setattr(main, "get_db_pool", lambda: pool)
    monkeypatch.setattr(main, "get_redis", lambda: redis)
    monkeypatch.setattr(main, "get_embedding", fake_embedding)
    monkeypatch.setattr(main, "push_trace_event", fake_trace)
    monkeypatch.setattr(
        main.app.state,
        "gateway_router",
        gateway_router,
        raising=False,
    )
    transport = httpx.ASGITransport(app=main.app)
    try:
        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://test",
        ) as client:
            yield client, provider, pool, trace_events, api_keys
    finally:
        await provider.aclose()


def _auth(api_keys: dict[str, str], team: str = "team_a") -> dict[str, str]:
    return {"Authorization": f"Bearer {api_keys[team]}"}


def test_redact_pii_replaces_indian_identifiers() -> None:
    text = (
        "Call +91 9876543210 or alice@example.com. "
        "Aadhaar 1234-5678-9012; PAN ABCDE1234F."
    )

    redacted_text, any_redacted = redact_pii(text)

    assert any_redacted
    assert "[REDACTED_PHONE]" in redacted_text
    assert "[REDACTED_EMAIL]" in redacted_text
    assert "[REDACTED_AADHAAR]" in redacted_text
    assert "[REDACTED_PAN]" in redacted_text
    assert "9876543210" not in redacted_text
    assert "alice@example.com" not in redacted_text


def test_redact_email_before_phone_number_in_email_address() -> None:
    redacted_text, any_redacted = redact_pii("user.9876543210@example.com")

    assert any_redacted
    assert redacted_text == "[REDACTED_EMAIL]"


def test_redact_messages_handles_pydantic_and_nested_mapping_content() -> None:
    messages = [
        ChatCompletionMessage(
            role="user",
            content=[{"type": "text", "text": "Email alice@example.com"}],
        ),
        {"role": "user", "content": "Phone 9876543210"},
    ]

    redacted_messages, any_redacted = redact_messages(messages)

    assert any_redacted
    assert "[REDACTED_EMAIL]" in redacted_messages[0]["content"][0]["text"]
    assert "[REDACTED_PHONE]" in redacted_messages[1]["content"]
    assert "alice@example.com" in messages[0].content[0]["text"]


def test_check_blocked_topics_matches_case_insensitively() -> None:
    messages = [ChatCompletionMessage(role="user", content="Discuss TAX FRAUD")]

    with pytest.raises(HTTPException) as error:
        check_blocked_topics(messages, ["tax fraud"])

    assert error.value.status_code == 400
    assert error.value.detail == {"error": "blocked_topic", "topic": "tax fraud"}


@pytest.mark.parametrize(
    ("content", "response_format", "expected"),
    [
        ('{"ok": true}', {"type": "json_object"}, (True, None)),
        ("not json", {"type": "json_object"}, (False, "invalid")),
        (
            '{"name": "Ada"}',
            {
                "type": "json_schema",
                "json_schema": {"schema": {"required": ["name", "id"]}},
            },
            (False, "Missing required JSON schema keys: id"),
        ),
        (
            '{"name": "Ada", "id": 7}',
            {
                "type": "json_schema",
                "json_schema": {"schema": {"required": ["name", "id"]}},
            },
            (True, None),
        ),
    ],
)
def test_validate_json_response(
    content: str,
    response_format: dict[str, object],
    expected: tuple[bool, str | None],
) -> None:
    valid, error = validate_json_response(content, response_format)

    assert valid is expected[0]
    if expected[1] == "invalid":
        assert error is not None and error.startswith("Invalid JSON")
    else:
        assert error == expected[1]


@pytest.mark.asyncio
async def test_chat_redacts_pii_before_provider_and_trace(
    guardrail_gateway: GuardrailGatewayFixture,
) -> None:
    client, provider, _pool, trace_events, api_keys = guardrail_gateway
    raw_pii = "+91 9876543210 alice@example.com 1234-5678-9012 ABCDE1234F"

    response = await client.post(
        "/v1/chat/completions",
        headers=_auth(api_keys),
        json={
            "model": "auto",
            "messages": [{"role": "user", "content": raw_pii}],
        },
    )

    assert response.status_code == 200
    provider_content = provider.requests[0].messages[0].content
    assert isinstance(provider_content, str)
    assert "[REDACTED_PHONE]" in provider_content
    assert "[REDACTED_EMAIL]" in provider_content
    assert "[REDACTED_AADHAAR]" in provider_content
    assert "[REDACTED_PAN]" in provider_content
    assert all(raw_value not in str(trace_events[0]) for raw_value in raw_pii.split())
    assert trace_events[0]["pii_redacted"] == "true"


@pytest.mark.asyncio
async def test_trace_gateway_overhead_excludes_provider_wait(
    guardrail_gateway: GuardrailGatewayFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, provider, _pool, trace_events, api_keys = guardrail_gateway
    provider_complete = provider.complete

    async def slow_provider(request: Any) -> ChatCompletionResponse:
        await asyncio.sleep(0.05)
        return await provider_complete(request)

    monkeypatch.setattr(provider, "complete", slow_provider)
    response = await client.post(
        "/v1/chat/completions",
        headers=_auth(api_keys),
        json={
            "model": "auto",
            "messages": [{"role": "user", "content": "Measure gateway overhead."}],
        },
    )

    assert response.status_code == 200
    trace = trace_events[0]
    gateway_overhead_ms = int(trace["gateway_overhead_ms"])
    latency_ms = int(trace["latency_ms"])
    assert gateway_overhead_ms > 0
    assert gateway_overhead_ms < latency_ms


@pytest.mark.asyncio
async def test_blocked_topic_returns_400_before_provider_call(
    guardrail_gateway: GuardrailGatewayFixture,
) -> None:
    client, provider, _pool, _trace_events, api_keys = guardrail_gateway

    response = await client.post(
        "/v1/chat/completions",
        headers=_auth(api_keys),
        json={
            "model": "auto",
            "messages": [{"role": "user", "content": "Discuss TAX FRAUD"}],
        },
    )

    assert response.status_code == 400
    assert response.json()["detail"] == {
        "error": "blocked_topic",
        "topic": "tax fraud",
    }
    assert provider.complete_calls == 0


@pytest.mark.asyncio
async def test_exceeding_rpm_limit_returns_429_with_retry_after(
    guardrail_gateway: GuardrailGatewayFixture,
) -> None:
    client, _provider, _pool, _trace_events, api_keys = guardrail_gateway
    request_json = {
        "model": "auto",
        "messages": [{"role": "user", "content": "hello"}],
    }

    first_response = await client.post(
        "/v1/chat/completions",
        headers=_auth(api_keys),
        json=request_json,
    )
    second_response = await client.post(
        "/v1/chat/completions",
        headers=_auth(api_keys),
        json=request_json,
    )

    assert first_response.status_code == 200
    assert second_response.status_code == 429
    assert second_response.json()["detail"] == {"error": "rate_limit_exceeded"}
    assert second_response.headers["retry-after"] == "60"


@pytest.mark.asyncio
async def test_exceeding_team_budget_returns_429(
    guardrail_gateway: GuardrailGatewayFixture,
) -> None:
    client, provider, pool, _trace_events, api_keys = guardrail_gateway
    team = pool.teams_by_key_hash[
        hashlib.sha256(api_keys["team_a"].encode()).hexdigest()
    ]
    team["spent_inr"] = Decimal(100)

    response = await client.post(
        "/v1/chat/completions",
        headers=_auth(api_keys),
        json={
            "model": "auto",
            "messages": [{"role": "user", "content": "hello"}],
        },
    )

    assert response.status_code == 429
    assert response.json()["detail"] == {"error": "budget_exceeded"}
    assert provider.complete_calls == 0


@pytest.mark.asyncio
async def test_semantic_cache_isolated_between_teams(
    guardrail_gateway: GuardrailGatewayFixture,
) -> None:
    client, provider, pool, _trace_events, api_keys = guardrail_gateway
    team_a = pool.teams_by_key_hash[
        hashlib.sha256(api_keys["team_a"].encode()).hexdigest()
    ]
    cached_response = _completion("team A cached response")
    pool.cache_entries.append(
        {
            "team_id": team_a["id"],
            "model_or_policy": semantic_cache_key("auto", main.settings),
            "response_json": cached_response.model_dump_json(),
            "similarity": 1.0,
        }
    )
    request_json = {
        "model": "auto",
        "messages": [{"role": "user", "content": "same exact prompt"}],
    }

    team_a_response = await client.post(
        "/v1/chat/completions",
        headers=_auth(api_keys, "team_a"),
        json=request_json,
    )
    team_b_response = await client.post(
        "/v1/chat/completions",
        headers=_auth(api_keys, "team_b"),
        json=request_json,
    )

    assert team_a_response.status_code == 200
    assert team_a_response.headers["x-tomato-cache"] == "HIT"
    assert (
        team_a_response.json()["choices"][0]["message"]["content"]
        == "team A cached response"
    )
    assert team_b_response.status_code == 200
    assert team_b_response.headers["x-tomato-cache"] == "MISS"
    assert (
        team_b_response.json()["choices"][0]["message"]["content"]
        == "provider response"
    )
    assert provider.complete_calls == 1


@pytest.mark.asyncio
async def test_invalid_json_response_gets_one_redacted_repair_retry(
    guardrail_gateway: GuardrailGatewayFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, _provider, _pool, _trace_events, api_keys = guardrail_gateway
    gateway_router = main.app.state.gateway_router
    route_chat_completion = AsyncMock(
        side_effect=[
            (_completion("invalid +91 9876543210"), "groq", False),
            (_completion('{"ok": true}'), "groq", False),
        ]
    )
    monkeypatch.setattr(
        gateway_router,
        "route_chat_completion",
        route_chat_completion,
    )

    response = await client.post(
        "/v1/chat/completions",
        headers=_auth(api_keys),
        json={
            "model": "auto",
            "messages": [{"role": "user", "content": "Return JSON"}],
            "response_format": {"type": "json_object"},
        },
    )

    assert response.status_code == 200
    assert response.json()["choices"][0]["message"]["content"] == '{"ok": true}'
    assert route_chat_completion.await_count == 2
    repair_request = route_chat_completion.await_args_list[1].args[0]
    assert repair_request.messages[-2].content == "invalid [REDACTED_PHONE]"
    assert "Invalid JSON" in repair_request.messages[-1].content
    assert response.json()["usage"] == {
        "prompt_tokens": 8,
        "completion_tokens": 4,
        "total_tokens": 12,
    }


@pytest.mark.asyncio
async def test_streaming_json_validation_repairs_before_emitting_sse(
    guardrail_gateway: GuardrailGatewayFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, _provider, _pool, _trace_events, api_keys = guardrail_gateway
    gateway_router = main.app.state.gateway_router

    async def invalid_stream() -> AsyncIterator[dict[str, Any]]:
        yield {
            "id": "chatcmpl-invalid",
            "object": "chat.completion.chunk",
            "choices": [
                {
                    "index": 0,
                    "delta": {"content": "invalid +91 9876543210"},
                    "finish_reason": None,
                }
            ],
            "usage": {"prompt_tokens": 3, "completion_tokens": 1},
        }

    route_chat_completion = AsyncMock(
        side_effect=[
            (invalid_stream(), "groq", False),
            (_completion('{"ok": true}'), "groq", False),
        ]
    )
    monkeypatch.setattr(
        gateway_router,
        "route_chat_completion",
        route_chat_completion,
    )

    response = await client.post(
        "/v1/chat/completions",
        headers=_auth(api_keys),
        json={
            "model": "auto",
            "messages": [{"role": "user", "content": "Return JSON"}],
            "stream": True,
            "response_format": {"type": "json_object"},
        },
    )

    chunks = [
        json.loads(line.removeprefix("data: "))
        for line in response.text.splitlines()
        if line.startswith("data: {")
    ]
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert chunks[0]["choices"][0]["delta"]["content"] == '{"ok": true}'
    assert route_chat_completion.await_count == 2
    repair_request = route_chat_completion.await_args_list[1].args[0]
    assert repair_request.stream is False
    assert repair_request.messages[-2].content == "invalid [REDACTED_PHONE]"
