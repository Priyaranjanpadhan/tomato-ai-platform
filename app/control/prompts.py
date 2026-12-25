import json
import re
from typing import Annotated, Any
from uuid import UUID

import asyncpg
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field, field_validator
from redis.exceptions import RedisError

from app.db import get_db_pool
from app.redis_client import get_redis

router = APIRouter(prefix="/api/prompts", tags=["prompts"])

_PLACEHOLDER_PATTERN = re.compile(r"{{\s*[A-Za-z_][A-Za-z0-9_]*\s*}}")
_PLACEHOLDER_NAME_PATTERN = re.compile(r"{{\s*([A-Za-z_][A-Za-z0-9_]*)\s*}}")
_PLACEHOLDER_TOKEN_PATTERN = re.compile(r"{{.*?}}")


class PromptCreateRequest(BaseModel):
    name: str = Field(min_length=1)
    template: str = Field(min_length=1)

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str) -> str:
        name = value.strip()
        if not name:
            raise ValueError("Prompt name must not be blank.")
        return name

    @field_validator("template")
    @classmethod
    def validate_template(cls, value: str) -> str:
        tokens = _PLACEHOLDER_TOKEN_PATTERN.findall(value)
        if (
            value.count("{{") != len(tokens)
            or value.count("}}") != len(tokens)
            or any(not _PLACEHOLDER_PATTERN.fullmatch(token) for token in tokens)
        ):
            raise ValueError("Prompt placeholders must use {{variable}} syntax.")
        return value


class PromptTestCase(BaseModel):
    variables: dict[str, Any] = Field(default_factory=dict)
    expected_contains: str = Field(min_length=1)


class PromptEvalRequest(BaseModel):
    version_a: int = Field(gt=0)
    version_b: int = Field(gt=0)
    test_cases: list[PromptTestCase] = Field(min_length=1)

    @field_validator("test_cases")
    @classmethod
    def validate_test_cases(
        cls,
        test_cases: list[PromptTestCase],
    ) -> list[PromptTestCase]:
        if any(not case.expected_contains.strip() for case in test_cases):
            raise ValueError("expected_contains must not be blank.")
        return test_cases


async def _lock_prompt_name(connection: asyncpg.Connection, name: str) -> None:
    await connection.fetchval(
        "SELECT pg_advisory_xact_lock(hashtextextended($1, 0))",
        name,
    )


@router.post("")
async def create_prompt_version(
    request: PromptCreateRequest,
    pool: Annotated[asyncpg.Pool, Depends(get_db_pool)],
) -> dict[str, Any]:
    async with pool.acquire() as connection, connection.transaction():
        await _lock_prompt_name(connection, request.name)
        version = await connection.fetchval(
            "SELECT COALESCE(MAX(version), 0) + 1 FROM prompts WHERE name = $1",
            request.name,
        )
        prompt = await connection.fetchrow(
            """
            INSERT INTO prompts (name, version, template)
            VALUES ($1, $2, $3)
            RETURNING id, name, version, template, is_active, created_at
            """,
            request.name,
            version,
            request.template,
        )
        if prompt is None:
            raise RuntimeError("Prompt creation did not return the inserted row.")
    return dict(prompt)


@router.get("")
async def list_prompt_versions(
    pool: Annotated[asyncpg.Pool, Depends(get_db_pool)],
) -> dict[str, list[dict[str, Any]]]:
    rows = await pool.fetch(
        """
        SELECT id, name, version, template, is_active, created_at
        FROM prompts
        ORDER BY name, version
        """
    )
    return {"prompts": [dict(row) for row in rows]}


@router.post("/{name}/promote/{version}")
async def promote_prompt_version(
    name: str,
    version: int,
    pool: Annotated[asyncpg.Pool, Depends(get_db_pool)],
) -> dict[str, Any]:
    async with pool.acquire() as connection, connection.transaction():
        await _lock_prompt_name(connection, name)
        prompt = await connection.fetchrow(
            """
            SELECT id
            FROM prompts
            WHERE name = $1 AND version = $2
            FOR UPDATE
            """,
            name,
            version,
        )
        if prompt is None:
            raise HTTPException(
                status_code=404, detail={"error": "prompt_version_not_found"}
            )

        await connection.execute(
            """
            UPDATE prompts
            SET is_active = (version = $2)
            WHERE name = $1
            """,
            name,
            version,
        )
        promoted = await connection.fetchrow(
            """
            SELECT id, name, version, template, is_active, created_at
            FROM prompts
            WHERE name = $1 AND version = $2
            """,
            name,
            version,
        )
    if promoted is None:
        raise RuntimeError("Prompt promotion did not return the active version.")
    return dict(promoted)


@router.post("/{name}/eval")
async def queue_prompt_evaluation(
    name: str,
    request: PromptEvalRequest,
    pool: Annotated[asyncpg.Pool, Depends(get_db_pool)],
) -> dict[str, str]:
    prompt_rows = await pool.fetch(
        """
        SELECT version, template
        FROM prompts
        WHERE name = $1 AND version = ANY($2::int[])
        """,
        name,
        [request.version_a, request.version_b],
    )
    templates = {int(row["version"]): str(row["template"]) for row in prompt_rows}
    if request.version_a not in templates or request.version_b not in templates:
        raise HTTPException(
            status_code=404, detail={"error": "prompt_version_not_found"}
        )

    for test_case in request.test_cases:
        for version in (request.version_a, request.version_b):
            required_variables = set(
                _PLACEHOLDER_NAME_PATTERN.findall(templates[version])
            )
            if not required_variables.issubset(test_case.variables):
                raise HTTPException(
                    status_code=422,
                    detail={"error": "missing_test_case_variables"},
                )

    run = await pool.fetchrow(
        """
        INSERT INTO eval_runs (prompt_name, version_a, version_b, status)
        VALUES ($1, $2, $3, 'queued')
        RETURNING id, status
        """,
        name,
        request.version_a,
        request.version_b,
    )
    if run is None:
        raise RuntimeError("Evaluation run creation did not return the inserted row.")

    stream_payload = {
        "run_id": str(run["id"]),
        "prompt_name": name,
        "version_a": str(request.version_a),
        "version_b": str(request.version_b),
        "test_cases": json.dumps(
            [test_case.model_dump(mode="json") for test_case in request.test_cases],
            ensure_ascii=False,
        ),
    }
    try:
        await get_redis().xadd("tomato:evals", stream_payload)
    except RedisError as error:
        await pool.execute(
            """
            UPDATE eval_runs
            SET status = 'failed',
                results_json = $2::jsonb
            WHERE id = $1
            """,
            run["id"],
            json.dumps({"error": "Unable to queue evaluation run."}),
        )
        raise HTTPException(
            status_code=503,
            detail={"error": "eval_queue_unavailable"},
        ) from error

    return {"run_id": str(run["id"]), "status": str(run["status"])}


@router.get("/eval/{run_id}")
async def get_prompt_evaluation(
    run_id: UUID,
    pool: Annotated[asyncpg.Pool, Depends(get_db_pool)],
) -> dict[str, Any]:
    run = await pool.fetchrow(
        """
        SELECT id, prompt_name, version_a, version_b, status, results_json, created_at
        FROM eval_runs
        WHERE id = $1
        """,
        run_id,
    )
    if run is None:
        raise HTTPException(status_code=404, detail={"error": "eval_run_not_found"})

    results = run["results_json"]
    if isinstance(results, (str, bytes)):
        results = json.loads(results)
    return {
        "run_id": str(run["id"]),
        "prompt_name": run["prompt_name"],
        "version_a": run["version_a"],
        "version_b": run["version_b"],
        "status": run["status"],
        "results_json": results,
        "created_at": run["created_at"],
    }
