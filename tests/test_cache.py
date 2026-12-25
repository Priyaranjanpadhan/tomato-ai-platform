from __future__ import annotations

import math
from typing import Self
from uuid import uuid4

import httpx
import pytest
from pydantic import SecretStr

from app.config import Settings
from app.gateway import cache
from app.gateway.cache import (
    EMBEDDING_DIMENSIONS,
    GEMINI_EMBEDDING_MODEL,
    get_embedding,
    is_cacheable,
    lookup_semantic_cache,
    semantic_cache_key,
    store_semantic_cache,
)
from app.schemas import ChatCompletionRequest
from tests.fakes import FakeCachePool


@pytest.mark.asyncio
async def test_get_embedding_falls_back_to_deterministic_normalized_vector() -> None:
    settings = Settings(GEMINI_API_KEY=None)

    first = await get_embedding("offline test", settings)
    second = await get_embedding("offline test", settings)

    assert len(first) == EMBEDDING_DIMENSIONS
    assert first == second
    assert math.isclose(math.sqrt(sum(value * value for value in first)), 1.0)


@pytest.mark.asyncio
async def test_get_embedding_uses_gemini_endpoint(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    embedding_values = [0.25] * EMBEDDING_DIMENSIONS

    class FakeResponse:
        def raise_for_status(self) -> None:
            return None

        def json(self) -> dict[str, object]:
            return {"embedding": {"values": embedding_values}}

    class FakeClient:
        def __init__(self, timeout: float) -> None:
            self.timeout = timeout

        async def __aenter__(self) -> Self:
            return self

        async def __aexit__(
            self,
            exc_type: object,
            exc_value: object,
            traceback: object,
        ) -> None:
            assert exc_type is None
            assert exc_value is None
            assert traceback is None

        async def post(
            self,
            url: str,
            *,
            headers: dict[str, str],
            json: dict[str, object],
        ) -> FakeResponse:
            assert self.timeout == 30.0
            assert url == cache.GEMINI_EMBEDDING_ENDPOINT
            assert headers == {"x-goog-api-key": "test-key"}
            assert json["model"] == f"models/{GEMINI_EMBEDDING_MODEL}"
            assert json["content"] == {"parts": [{"text": "hello"}]}
            assert json["outputDimensionality"] == EMBEDDING_DIMENSIONS
            return FakeResponse()

    monkeypatch.setattr(httpx, "AsyncClient", lambda timeout: FakeClient(timeout))
    settings = Settings(GEMINI_API_KEY=SecretStr("test-key"))

    assert await get_embedding("hello", settings) == embedding_values


def test_semantic_cache_key_separates_embedding_backends() -> None:
    gemini_settings = Settings(GEMINI_API_KEY=SecretStr("test-key"))
    fallback_settings = Settings(GEMINI_API_KEY=None)

    gemini_key = semantic_cache_key("auto", gemini_settings)
    fallback_key = semantic_cache_key("auto", fallback_settings)

    assert gemini_key == f"auto:embedding={GEMINI_EMBEDDING_MODEL}"
    assert fallback_key == "auto:embedding=sha256-fallback-v1"


@pytest.mark.asyncio
async def test_lookup_semantic_cache_is_team_scoped_and_checks_similarity() -> None:
    team_id = uuid4()
    pool = FakeCachePool({"response_json": {"cached": True}, "similarity": 0.95})

    cached = await lookup_semantic_cache(
        pool, team_id, "auto", [0.0] * EMBEDDING_DIMENSIONS, 0.92
    )

    assert cached == {"cached": True}
    query, args = pool.fetchrow_calls[0]
    assert "WHERE team_id = $1" in query
    assert "model_or_policy = $2" in query
    assert args[0:2] == (team_id, "auto")
    assert "ORDER BY embedding <=> $3::vector ASC" in query


@pytest.mark.asyncio
async def test_lookup_semantic_cache_rejects_below_threshold() -> None:
    pool = FakeCachePool({"response_json": {"cached": True}, "similarity": 0.8})

    cached = await lookup_semantic_cache(
        pool, uuid4(), "auto", [0.0] * EMBEDDING_DIMENSIONS, 0.92
    )

    assert cached is None


@pytest.mark.asyncio
async def test_store_semantic_cache_inserts_scoped_json_and_expiry() -> None:
    team_id = uuid4()
    pool = FakeCachePool()

    await store_semantic_cache(
        pool,
        team_id,
        "auto",
        "prompt",
        [0.0] * EMBEDDING_DIMENSIONS,
        {"answer": "cached"},
        120,
    )

    query, args = pool.execute_calls[0]
    assert "INSERT INTO semantic_cache" in query
    assert "team_id" in query
    assert args[0:3] == (team_id, "auto", "prompt")
    assert args[4] == '{"answer": "cached"}'
    assert args[5] == 120


def test_is_cacheable_bypasses_streaming_and_tool_requests() -> None:
    base = {"model": "auto", "messages": [{"role": "user", "content": "hi"}]}

    assert is_cacheable(ChatCompletionRequest(**base))
    assert not is_cacheable(ChatCompletionRequest(**base, stream=True))
    assert not is_cacheable(
        ChatCompletionRequest(
            **base,
            tools=[
                {
                    "type": "function",
                    "function": {"name": "lookup", "parameters": {}},
                }
            ],
        )
    )
