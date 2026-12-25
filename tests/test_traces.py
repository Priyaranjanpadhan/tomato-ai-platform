from uuid import uuid4

import httpx
import pytest
from fastapi import FastAPI

from app.control.traces import router
from app.db import get_db_pool
from tests.fakes import FakeTracePool


@pytest.mark.asyncio
async def test_list_traces_filters_and_paginates() -> None:
    team_id = uuid4()
    pool = FakeTracePool(traces=[{"request_id": "request-1", "provider": "groq"}])
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_db_pool] = lambda: pool
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get(
            "/api/traces",
            params={
                "team_id": str(team_id),
                "provider": "groq",
                "status_code": 429,
                "limit": 10,
                "offset": 20,
            },
        )

    assert response.status_code == 200
    assert response.json() == {
        "items": [{"request_id": "request-1", "provider": "groq"}],
        "limit": 10,
        "offset": 20,
    }
    query, arguments = pool.fetch_calls[0]
    assert "team_id = $1" in query
    assert "provider = $2" in query
    assert "status_code = $3" in query
    assert arguments == (team_id, "groq", 429, 10, 20)


@pytest.mark.asyncio
async def test_trace_metrics_include_percentiles_and_team_spend() -> None:
    pool = FakeTracePool(
        metrics={
            "total_requests": 12,
            "p50_latency_ms": 100.5,
            "p95_latency_ms": 300.0,
            "error_rate": 0.25,
            "cache_hit_rate": 0.5,
            "fallback_rate": 0.1,
        },
        spend_by_team=[{"team_name": "Team A", "spend_inr": 25.5}],
    )
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_db_pool] = lambda: pool
    transport = httpx.ASGITransport(app=app)

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/api/traces/metrics")

    assert response.status_code == 200
    assert response.json() == {
        "total_requests": 12,
        "p50_latency_ms": 100.5,
        "p95_latency_ms": 300.0,
        "error_rate": 0.25,
        "cache_hit_rate": 0.5,
        "fallback_rate": 0.1,
        "spend_by_team": [{"team_name": "Team A", "spend_inr": 25.5}],
    }
    metrics_query = pool.fetch_calls[0][0]
    assert "PERCENTILE_CONT(0.50)" in metrics_query
    assert "PERCENTILE_CONT(0.95)" in metrics_query
