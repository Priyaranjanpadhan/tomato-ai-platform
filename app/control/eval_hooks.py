import asyncio
import secrets
from decimal import Decimal
from typing import Annotated, Literal

import asyncpg
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from app.config import settings
from app.control.teams import create_team_with_key
from app.db import get_db_pool
from app.gateway.providers import PROVIDER_CATALOG
from app.redis_client import get_redis

EvalPolicy = Literal["cheapest", "fastest", "best_quality", "auto"]


class EvalTeamRequest(BaseModel):
    name: str | None = None
    monthly_budget_inr: Decimal | None = Field(default=None, gt=0)
    monthly_token_limit: int | None = Field(default=None, gt=0)
    rpm_limit: int | None = Field(default=None, gt=0)
    default_policy: EvalPolicy | None = None
    cache_similarity_threshold: float | None = Field(default=None, ge=0, le=1)
    cache_ttl_seconds: int | None = Field(default=None, gt=0)
    blocked_topics: list[str] | None = None


def require_eval_hooks_enabled() -> None:
    if not settings.ENABLE_EVAL_HOOKS:
        raise HTTPException(status_code=404)


router = APIRouter(
    prefix="/api/eval",
    tags=["eval"],
    dependencies=[Depends(require_eval_hooks_enabled)],
)


@router.post("/team")
async def create_eval_team(
    team_request: EvalTeamRequest,
    pool: Annotated[asyncpg.Pool, Depends(get_db_pool)],
) -> dict[str, str]:
    team_name = team_request.name
    if team_name is None or not team_name.strip():
        team_name = f"eval-team-{secrets.token_hex(8)}"

    team, api_key = await create_team_with_key(
        pool,
        name=team_name,
        monthly_budget_inr=(
            team_request.monthly_budget_inr
            if team_request.monthly_budget_inr is not None
            else Decimal("1000.0000")
        ),
        monthly_token_limit=(
            team_request.monthly_token_limit
            if team_request.monthly_token_limit is not None
            else 5_000_000
        ),
        rpm_limit=(
            team_request.rpm_limit if team_request.rpm_limit is not None else 60
        ),
        default_policy=(
            team_request.default_policy
            if team_request.default_policy is not None
            else "auto"
        ),
        cache_similarity_threshold=(
            team_request.cache_similarity_threshold
            if team_request.cache_similarity_threshold is not None
            else 0.92
        ),
        cache_ttl_seconds=(
            team_request.cache_ttl_seconds
            if team_request.cache_ttl_seconds is not None
            else 3600
        ),
        blocked_topics=team_request.blocked_topics or [],
    )
    return {
        "team_id": str(team["id"]),
        "api_key": api_key,
        "name": team_name,
    }


@router.get("/providers")
async def get_eval_providers() -> dict[str, list[dict[str, object]]]:
    redis = get_redis()
    provider_names = tuple(PROVIDER_CATALOG)
    open_circuits = await asyncio.gather(
        *(redis.get(f"cb:open:{provider}") for provider in provider_names)
    )

    providers = [
        {
            "name": provider,
            "default_model": entry["default_model"],
            "pricing": {
                "input_inr_per_1m_tokens": entry["input_cost_inr_per_1m_tokens"],
                "output_inr_per_1m_tokens": entry["output_cost_inr_per_1m_tokens"],
            },
            "circuit_breaker": "open" if is_open else "closed",
        }
        for (provider, entry), is_open in zip(
            PROVIDER_CATALOG.items(),
            open_circuits,
            strict=True,
        )
    ]
    return {"providers": providers}
