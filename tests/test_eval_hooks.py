from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import httpx
import pytest
from fastapi import FastAPI

from app.control import eval_hooks
from app.gateway.providers import PROVIDER_CATALOG
from tests.fakes import FakeRedis


def _test_app() -> FastAPI:
    app = FastAPI()
    app.include_router(eval_hooks.router)
    return app


@pytest.mark.asyncio
async def test_eval_endpoints_are_hidden_when_disabled(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        eval_hooks,
        "settings",
        SimpleNamespace(ENABLE_EVAL_HOOKS=False),
    )
    transport = httpx.ASGITransport(app=_test_app())

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/api/eval/providers")

    assert response.status_code == 404


@pytest.mark.asyncio
async def test_create_eval_team_uses_defaults_and_returns_generated_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        eval_hooks,
        "settings",
        SimpleNamespace(ENABLE_EVAL_HOOKS=True),
    )
    team_id = uuid4()
    create_team = AsyncMock(return_value=({"id": team_id}, "tmt_test-key"))
    monkeypatch.setattr(eval_hooks, "create_team_with_key", create_team)
    app = _test_app()
    app.dependency_overrides[eval_hooks.get_db_pool] = lambda: object()
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post("/api/eval/team", json={})

    assert response.status_code == 200
    response_body = response.json()
    assert response_body["team_id"] == str(team_id)
    assert response_body["api_key"] == "tmt_test-key"
    assert response_body["name"].startswith("eval-team-")
    call_kwargs = create_team.await_args.kwargs
    assert call_kwargs == {
        "name": response_body["name"],
        "monthly_budget_inr": Decimal("1000.0000"),
        "monthly_token_limit": 5_000_000,
        "rpm_limit": 60,
        "default_policy": "auto",
        "cache_similarity_threshold": 0.92,
        "cache_ttl_seconds": 3600,
        "blocked_topics": [],
    }


@pytest.mark.asyncio
async def test_create_eval_team_passes_optional_configuration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        eval_hooks,
        "settings",
        SimpleNamespace(ENABLE_EVAL_HOOKS=True),
    )
    create_team = AsyncMock(return_value=({"id": uuid4()}, "tmt_key"))
    monkeypatch.setattr(eval_hooks, "create_team_with_key", create_team)
    app = _test_app()
    app.dependency_overrides[eval_hooks.get_db_pool] = lambda: object()
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/api/eval/team",
            json={
                "name": "Research team",
                "monthly_budget_inr": "250.50",
                "monthly_token_limit": 12_000,
                "rpm_limit": 25,
                "default_policy": "fastest",
                "cache_similarity_threshold": 0.85,
                "cache_ttl_seconds": 900,
                "blocked_topics": ["restricted"],
            },
        )

    assert response.status_code == 200
    assert response.json()["name"] == "Research team"
    assert create_team.await_args.kwargs == {
        "name": "Research team",
        "monthly_budget_inr": Decimal("250.50"),
        "monthly_token_limit": 12_000,
        "rpm_limit": 25,
        "default_policy": "fastest",
        "cache_similarity_threshold": 0.85,
        "cache_ttl_seconds": 900,
        "blocked_topics": ["restricted"],
    }


@pytest.mark.asyncio
async def test_eval_providers_returns_catalog_and_redis_circuit_state(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        eval_hooks,
        "settings",
        SimpleNamespace(ENABLE_EVAL_HOOKS=True),
    )
    redis = FakeRedis()
    redis.values["cb:open:gemini"] = "open"
    monkeypatch.setattr(eval_hooks, "get_redis", lambda: redis)
    transport = httpx.ASGITransport(app=_test_app())

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/api/eval/providers")

    assert response.status_code == 200
    providers = response.json()["providers"]
    assert len(providers) == len(PROVIDER_CATALOG)
    for provider in providers:
        catalog_entry = PROVIDER_CATALOG[provider["name"]]
        assert provider["default_model"] == catalog_entry["default_model"]
        assert provider["pricing"] == {
            "input_inr_per_1m_tokens": catalog_entry["input_cost_inr_per_1m_tokens"],
            "output_inr_per_1m_tokens": catalog_entry["output_cost_inr_per_1m_tokens"],
        }
        assert provider["circuit_breaker"] == (
            "open" if provider["name"] == "gemini" else "closed"
        )
