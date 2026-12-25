import json
from uuid import uuid4

import httpx
import pytest
from fastapi import FastAPI

from app.control import prompts
from app.control.prompts import router
from app.db import get_db_pool
from tests.fakes import FakePromptPool, FakeRedis


def _app_with_pool(pool: FakePromptPool) -> FastAPI:
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[get_db_pool] = lambda: pool
    return app


@pytest.mark.asyncio
async def test_create_prompt_uses_next_version_for_name() -> None:
    pool = FakePromptPool(
        prompts=[
            {
                "id": uuid4(),
                "name": "welcome",
                "version": 1,
                "template": "old",
                "is_active": True,
                "created_at": None,
            },
            {
                "id": uuid4(),
                "name": "welcome",
                "version": 3,
                "template": "older",
                "is_active": False,
                "created_at": None,
            },
        ]
    )
    transport = httpx.ASGITransport(app=_app_with_pool(pool))

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/api/prompts",
            json={"name": "welcome", "template": "Hello {{name}}"},
        )

    assert response.status_code == 200
    assert response.json()["version"] == 4
    assert response.json()["is_active"] is False
    assert response.json()["template"] == "Hello {{name}}"


@pytest.mark.asyncio
async def test_create_prompt_rejects_invalid_template_placeholder() -> None:
    pool = FakePromptPool()
    transport = httpx.ASGITransport(app=_app_with_pool(pool))

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/api/prompts",
            json={"name": "welcome", "template": "Hello {{first-name}}"},
        )

    assert response.status_code == 422
    assert pool.prompts == []


@pytest.mark.asyncio
async def test_list_prompt_versions_returns_active_flags() -> None:
    pool = FakePromptPool(
        prompts=[
            {
                "id": uuid4(),
                "name": "welcome",
                "version": 1,
                "template": "v1",
                "is_active": False,
                "created_at": None,
            },
            {
                "id": uuid4(),
                "name": "welcome",
                "version": 2,
                "template": "v2",
                "is_active": True,
                "created_at": None,
            },
        ]
    )
    transport = httpx.ASGITransport(app=_app_with_pool(pool))

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/api/prompts")

    assert response.status_code == 200
    prompts = response.json()["prompts"]
    assert [prompt["version"] for prompt in prompts] == [1, 2]
    assert [prompt["is_active"] for prompt in prompts] == [False, True]


@pytest.mark.asyncio
async def test_promote_prompt_version_deactivates_its_siblings() -> None:
    pool = FakePromptPool(
        prompts=[
            {
                "id": uuid4(),
                "name": "welcome",
                "version": 1,
                "template": "v1",
                "is_active": True,
                "created_at": None,
            },
            {
                "id": uuid4(),
                "name": "welcome",
                "version": 2,
                "template": "v2",
                "is_active": False,
                "created_at": None,
            },
        ]
    )
    transport = httpx.ASGITransport(app=_app_with_pool(pool))

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post("/api/prompts/welcome/promote/2")

    assert response.status_code == 200
    assert response.json()["version"] == 2
    assert response.json()["is_active"] is True
    assert [prompt["is_active"] for prompt in pool.prompts] == [False, True]


@pytest.mark.asyncio
async def test_eval_enqueue_matches_worker_event_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pool = FakePromptPool(
        prompts=[
            {
                "id": uuid4(),
                "name": "welcome",
                "version": 1,
                "template": "Hello {{name}}",
                "is_active": True,
                "created_at": None,
            },
            {
                "id": uuid4(),
                "name": "welcome",
                "version": 2,
                "template": "Hi {{name}}",
                "is_active": False,
                "created_at": None,
            },
        ]
    )
    redis = FakeRedis()
    monkeypatch.setattr(prompts, "get_redis", lambda: redis)
    transport = httpx.ASGITransport(app=_app_with_pool(pool))

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/api/prompts/welcome/eval",
            json={
                "version_a": 1,
                "version_b": 2,
                "test_cases": [
                    {
                        "variables": {"name": "Ravi"},
                        "expected_contains": "welcome",
                    }
                ],
            },
        )

    assert response.status_code == 200
    assert len(pool.eval_runs) == 1
    run = pool.eval_runs[0]
    assert response.json() == {"run_id": str(run["id"]), "status": "queued"}
    stream_name, payload = redis.stream_entries[0]
    assert stream_name == "tomato:evals"
    assert payload["run_id"] == str(run["id"])
    assert payload["prompt_name"] == "welcome"
    assert payload["version_a"] == "1"
    assert payload["version_b"] == "2"
    assert json.loads(payload["test_cases"]) == [
        {"variables": {"name": "Ravi"}, "expected_contains": "welcome"}
    ]


@pytest.mark.asyncio
async def test_eval_status_returns_parsed_results_json() -> None:
    run_id = uuid4()
    pool = FakePromptPool(
        eval_runs=[
            {
                "id": run_id,
                "prompt_name": "welcome",
                "version_a": 1,
                "version_b": 2,
                "status": "completed",
                "results_json": '{"summary": {"accuracy": 1.0}}',
                "created_at": None,
            }
        ]
    )
    transport = httpx.ASGITransport(app=_app_with_pool(pool))

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get(f"/api/prompts/eval/{run_id}")

    assert response.status_code == 200
    assert response.json()["status"] == "completed"
    assert response.json()["results_json"] == {"summary": {"accuracy": 1.0}}
