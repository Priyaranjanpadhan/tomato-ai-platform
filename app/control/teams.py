import hashlib
import secrets
import time
from collections.abc import Sequence
from decimal import Decimal
from typing import Any, Protocol
from uuid import UUID

import asyncpg
from fastapi import HTTPException


class TeamBudgetRow(Protocol):
    def __getitem__(self, key: str) -> Any: ...


class RateLimitRedis(Protocol):
    async def incr(self, key: str) -> int: ...

    async def expire(self, key: str, seconds: int) -> bool: ...


def _unauthorized() -> HTTPException:
    return HTTPException(
        status_code=401,
        detail={"error": "invalid_api_key"},
        headers={"WWW-Authenticate": "Bearer"},
    )


async def authenticate_api_key(
    authorization: str | None,
    pool: asyncpg.Pool,
) -> asyncpg.Record:
    if authorization is None:
        raise _unauthorized()

    parts = authorization.split()
    if len(parts) != 2 or parts[0].lower() != "bearer":
        raise _unauthorized()

    key_hash = hashlib.sha256(parts[1].encode("utf-8")).hexdigest()
    team = await pool.fetchrow(
        """
        SELECT
            teams.*,
            api_keys.id AS api_key_id,
            api_keys.key_hash AS api_key_hash,
            api_keys.key_prefix,
            api_keys.rpm_limit
        FROM api_keys
        JOIN teams ON teams.id = api_keys.team_id
        WHERE api_keys.key_hash = $1
          AND api_keys.is_active = TRUE
        """,
        key_hash,
    )
    if team is None:
        raise _unauthorized()
    return team


async def check_rpm_limit(
    redis: RateLimitRedis,
    key_hash: str,
    rpm_limit: int,
) -> None:
    current_minute = int(time.time() // 60)
    counter_key = f"rpm:{key_hash}:{current_minute}"
    request_count = await redis.incr(counter_key)
    if request_count == 1:
        await redis.expire(counter_key, 65)

    if request_count > rpm_limit:
        raise HTTPException(
            status_code=429,
            detail={"error": "rate_limit_exceeded"},
            headers={"Retry-After": "60"},
        )


def check_team_budget(team: TeamBudgetRow) -> None:
    spent_inr = Decimal(str(team["spent_inr"]))
    monthly_budget_inr = Decimal(str(team["monthly_budget_inr"]))
    used_tokens = int(team["used_tokens"])
    monthly_token_limit = int(team["monthly_token_limit"])

    if spent_inr >= monthly_budget_inr or used_tokens >= monthly_token_limit:
        raise HTTPException(
            status_code=429,
            detail={"error": "budget_exceeded"},
        )


async def record_team_usage(
    pool: asyncpg.Pool,
    team_id: UUID,
    cost_inr: Decimal | float,
    total_tokens: int,
) -> None:
    await pool.execute(
        """
        UPDATE teams
        SET spent_inr = spent_inr + $2,
            used_tokens = used_tokens + $3
        WHERE id = $1
        """,
        team_id,
        Decimal(str(cost_inr)),
        total_tokens,
    )


async def create_team_with_key(
    pool: asyncpg.Pool,
    name: str,
    monthly_budget_inr: Decimal = Decimal("1000.0000"),
    monthly_token_limit: int = 5_000_000,
    rpm_limit: int = 60,
    default_policy: str = "auto",
    cache_similarity_threshold: float = 0.92,
    cache_ttl_seconds: int = 3600,
    blocked_topics: Sequence[str] = (),
) -> tuple[asyncpg.Record, str]:
    raw_api_key = f"tmt_{secrets.token_urlsafe(32)}"
    key_hash = hashlib.sha256(raw_api_key.encode("utf-8")).hexdigest()
    key_prefix = raw_api_key[:12]

    async with pool.acquire() as connection, connection.transaction():
        team = await connection.fetchrow(
            """
            INSERT INTO teams (
                name,
                monthly_budget_inr,
                monthly_token_limit,
                default_policy,
                cache_similarity_threshold,
                cache_ttl_seconds,
                blocked_topics
            )
            VALUES ($1, $2, $3, $4, $5, $6, $7)
            RETURNING *
            """,
            name,
            monthly_budget_inr,
            monthly_token_limit,
            default_policy,
            cache_similarity_threshold,
            cache_ttl_seconds,
            list(blocked_topics),
        )
        if team is None:
            raise RuntimeError("Team creation did not return the inserted row.")

        await connection.execute(
            """
            INSERT INTO api_keys (team_id, key_hash, key_prefix, rpm_limit)
            VALUES ($1, $2, $3, $4)
            """,
            team["id"],
            key_hash,
            key_prefix,
            rpm_limit,
        )

    return team, raw_api_key
