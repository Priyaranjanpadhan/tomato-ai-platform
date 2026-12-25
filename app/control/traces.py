from typing import Annotated
from uuid import UUID

import asyncpg
from fastapi import APIRouter, Depends, Query

from app.db import get_db_pool

router = APIRouter(prefix="/api/traces", tags=["traces"])


@router.get("")
async def list_traces(
    pool: Annotated[asyncpg.Pool, Depends(get_db_pool)],
    team_id: UUID | None = None,
    provider: str | None = None,
    status_code: int | None = None,
    limit: Annotated[int, Query(ge=1, le=200)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> dict[str, object]:
    filters: list[str] = []
    arguments: list[object] = []
    for column, value in (
        ("team_id", team_id),
        ("provider", provider),
        ("status_code", status_code),
    ):
        if value is not None:
            arguments.append(value)
            filters.append(f"{column} = ${len(arguments)}")

    where_clause = f"WHERE {' AND '.join(filters)}" if filters else ""
    arguments.extend((limit, offset))
    rows = await pool.fetch(
        f"""
        SELECT
            id,
            request_id,
            team_id,
            provider,
            model,
            policy,
            status_code,
            latency_ms,
            gateway_overhead_ms,
            prompt_tokens,
            completion_tokens,
            cost_inr,
            cache_hit,
            fallback_used,
            pii_redacted,
            error_message,
            redacted_prompt,
            created_at
        FROM traces
        {where_clause}
        ORDER BY created_at DESC
        LIMIT ${len(arguments) - 1}
        OFFSET ${len(arguments)}
        """,
        *arguments,
    )
    return {
        "items": [dict(row) for row in rows],
        "limit": limit,
        "offset": offset,
    }


@router.get("/metrics")
async def get_trace_metrics(
    pool: Annotated[asyncpg.Pool, Depends(get_db_pool)],
) -> dict[str, object]:
    metrics = await pool.fetchrow(
        """
        SELECT
            COUNT(*) AS total_requests,
            COALESCE(
                PERCENTILE_CONT(0.50) WITHIN GROUP (ORDER BY latency_ms),
                0
            ) AS p50_latency_ms,
            COALESCE(
                PERCENTILE_CONT(0.95) WITHIN GROUP (ORDER BY latency_ms),
                0
            ) AS p95_latency_ms,
            COALESCE(AVG((status_code >= 400)::int), 0) AS error_rate,
            COALESCE(AVG(cache_hit::int), 0) AS cache_hit_rate,
            COALESCE(AVG(fallback_used::int), 0) AS fallback_rate
        FROM traces
        """
    )
    spend_rows = await pool.fetch(
        """
        SELECT
            teams.name AS team_name,
            COALESCE(SUM(traces.cost_inr), 0) AS spend_inr
        FROM teams
        LEFT JOIN traces ON traces.team_id = teams.id
        GROUP BY teams.id, teams.name
        ORDER BY spend_inr DESC, teams.name
        """
    )

    return {
        "total_requests": int(metrics["total_requests"]),
        "p50_latency_ms": float(metrics["p50_latency_ms"]),
        "p95_latency_ms": float(metrics["p95_latency_ms"]),
        "error_rate": float(metrics["error_rate"]),
        "cache_hit_rate": float(metrics["cache_hit_rate"]),
        "fallback_rate": float(metrics["fallback_rate"]),
        "spend_by_team": [
            {
                "team_name": row["team_name"],
                "spend_inr": float(row["spend_inr"]),
            }
            for row in spend_rows
        ],
    }
