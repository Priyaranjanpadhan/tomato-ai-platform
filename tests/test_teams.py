import hashlib
from contextlib import asynccontextmanager
from decimal import Decimal
from typing import Any
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from fastapi import HTTPException

from app.control import teams
from app.control.teams import (
    authenticate_api_key,
    check_rpm_limit,
    check_team_budget,
    create_team_with_key,
    record_team_usage,
)
from tests.fakes import FakeRedis


@pytest.mark.asyncio
async def test_authenticate_api_key_hashes_and_joins_active_key() -> None:
    team = {"id": uuid4(), "rpm_limit": 30}
    pool = type("FakePool", (), {"fetchrow": AsyncMock(return_value=team)})()

    result = await authenticate_api_key("Bearer tmt_secret", pool)

    query, key_hash = pool.fetchrow.call_args.args
    assert result is team
    assert key_hash == hashlib.sha256(b"tmt_secret").hexdigest()
    assert "JOIN teams" in query
    assert "api_keys.is_active = TRUE" in query


@pytest.mark.asyncio
@pytest.mark.parametrize("authorization", [None, "", "Basic value", "Bearer"])
async def test_authenticate_api_key_rejects_missing_or_malformed_header(
    authorization: str | None,
) -> None:
    pool = type("FakePool", (), {"fetchrow": AsyncMock()})()

    with pytest.raises(HTTPException) as error:
        await authenticate_api_key(authorization, pool)

    assert error.value.status_code == 401
    pool.fetchrow.assert_not_awaited()


@pytest.mark.asyncio
async def test_rpm_limit_uses_minute_counter_with_ttl(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    redis = FakeRedis()
    monkeypatch.setattr(teams.time, "time", lambda: 120.0)

    await check_rpm_limit(redis, "abc123", rpm_limit=1)
    with pytest.raises(HTTPException) as error:
        await check_rpm_limit(redis, "abc123", rpm_limit=1)

    assert redis.values["rpm:abc123:2"] == 2
    assert redis.expirations["rpm:abc123:2"] == 65
    assert error.value.status_code == 429
    assert error.value.detail == {"error": "rate_limit_exceeded"}
    assert error.value.headers == {"Retry-After": "60"}


def test_team_budget_rejects_exhausted_money_or_token_limit() -> None:
    check_team_budget(
        {
            "spent_inr": Decimal("9.99"),
            "monthly_budget_inr": Decimal("10.00"),
            "used_tokens": 99,
            "monthly_token_limit": 100,
        }
    )

    for field, value in (("spent_inr", Decimal("10.00")), ("used_tokens", 100)):
        team: dict[str, Any] = {
            "spent_inr": Decimal(0),
            "monthly_budget_inr": Decimal("10.00"),
            "used_tokens": 0,
            "monthly_token_limit": 100,
        }
        team[field] = value
        with pytest.raises(HTTPException) as error:
            check_team_budget(team)
        assert error.value.status_code == 429
        assert error.value.detail == {"error": "budget_exceeded"}


@pytest.mark.asyncio
async def test_record_team_usage_uses_atomic_increments() -> None:
    pool = type("FakePool", (), {"execute": AsyncMock()})()
    team_id = uuid4()

    await record_team_usage(pool, team_id, 1.25, 42)

    query, received_team_id, cost_inr, total_tokens = pool.execute.call_args.args
    assert "spent_inr = spent_inr + $2" in query
    assert "used_tokens = used_tokens + $3" in query
    assert received_team_id == team_id
    assert cost_inr == Decimal("1.25")
    assert total_tokens == 42


class _FakeConnection:
    def __init__(self, team: dict[str, Any]) -> None:
        self.team = team
        self.team_insert: tuple[Any, ...] | None = None
        self.key_insert: tuple[Any, ...] | None = None
        self.transaction_committed = False

    @asynccontextmanager
    async def transaction(self):
        yield
        self.transaction_committed = True

    async def fetchrow(self, query: str, *args: Any) -> dict[str, Any]:
        self.team_insert = (query, *args)
        return self.team

    async def execute(self, query: str, *args: Any) -> str:
        self.key_insert = (query, *args)
        return "INSERT 0 1"


class _FakeTeamPool:
    def __init__(self, connection: _FakeConnection) -> None:
        self.connection = connection

    @asynccontextmanager
    async def acquire(self):
        yield self.connection


@pytest.mark.asyncio
async def test_create_team_with_key_stores_only_the_hash() -> None:
    team_id = uuid4()
    connection = _FakeConnection({"id": team_id, "name": "team"})
    pool = _FakeTeamPool(connection)

    team, raw_api_key = await create_team_with_key(
        pool,
        "team",
        monthly_budget_inr=Decimal("250.00"),
        monthly_token_limit=10_000,
        rpm_limit=25,
    )

    assert team["id"] == team_id
    assert raw_api_key.startswith("tmt_")
    assert connection.transaction_committed
    assert connection.team_insert is not None
    assert connection.key_insert is not None
    assert "cache_similarity_threshold" in connection.team_insert[0]
    assert connection.team_insert[1:] == (
        "team",
        Decimal("250.00"),
        10_000,
        "auto",
        0.92,
        3600,
        [],
    )
    _, inserted_team_id, key_hash, key_prefix, rpm_limit = connection.key_insert
    assert inserted_team_id == team_id
    assert key_hash == hashlib.sha256(raw_api_key.encode()).hexdigest()
    assert key_prefix == raw_api_key[:12]
    assert raw_api_key not in connection.key_insert
    assert rpm_limit == 25
