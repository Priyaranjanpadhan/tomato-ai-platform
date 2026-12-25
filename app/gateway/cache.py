import hashlib
import json
import math
from collections.abc import Sequence
from typing import Any
from uuid import UUID

import asyncpg
import httpx
from pydantic import SecretStr

from app.config import Settings
from app.schemas import ChatCompletionRequest

EMBEDDING_DIMENSIONS = 768
GEMINI_EMBEDDING_MODEL = "gemini-embedding-001"
GEMINI_EMBEDDING_ENDPOINT = (
    "https://generativelanguage.googleapis.com/v1beta/models/"
    f"{GEMINI_EMBEDDING_MODEL}:embedContent"
)


def _fallback_embedding(text: str) -> list[float]:
    text_bytes = text.encode("utf-8")
    values: list[float] = []
    for block in range((EMBEDDING_DIMENSIONS + 31) // 32):
        digest = hashlib.sha256(text_bytes + block.to_bytes(4, "big")).digest()
        values.extend((byte - 127.5) / 127.5 for byte in digest)

    values = values[:EMBEDDING_DIMENSIONS]
    norm = math.sqrt(math.fsum(value * value for value in values))
    if norm == 0:
        return [1.0] + [0.0] * (EMBEDDING_DIMENSIONS - 1)
    return [value / norm for value in values]


async def get_embedding(text: str, settings: Settings) -> list[float]:
    api_key = _gemini_api_key(settings)
    if api_key is None:
        return _fallback_embedding(text)

    async with httpx.AsyncClient(timeout=30.0) as client:
        response = await client.post(
            GEMINI_EMBEDDING_ENDPOINT,
            headers={"x-goog-api-key": api_key},
            json={
                "model": f"models/{GEMINI_EMBEDDING_MODEL}",
                "content": {"parts": [{"text": text}]},
                "outputDimensionality": EMBEDDING_DIMENSIONS,
            },
        )
    response.raise_for_status()

    try:
        payload = response.json()
    except ValueError as error:
        raise RuntimeError("Gemini returned invalid embedding JSON.") from error

    embedding = payload.get("embedding") if isinstance(payload, dict) else None
    values = embedding.get("values") if isinstance(embedding, dict) else None
    if not isinstance(values, list) or len(values) != EMBEDDING_DIMENSIONS:
        raise RuntimeError(
            f"Gemini must return an embedding with {EMBEDDING_DIMENSIONS} values."
        )
    if any(
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
        for value in values
    ):
        raise RuntimeError("Gemini returned non-numeric embedding values.")
    return [float(value) for value in values]


def semantic_cache_key(model_or_policy: str, settings: Settings) -> str:
    embedding_backend = (
        GEMINI_EMBEDDING_MODEL
        if _gemini_api_key(settings) is not None
        else "sha256-fallback-v1"
    )
    return f"{model_or_policy}:embedding={embedding_backend}"


def _gemini_api_key(settings: Settings) -> str | None:
    api_key = settings.GEMINI_API_KEY
    if isinstance(api_key, SecretStr):
        api_key = api_key.get_secret_value()
    if api_key is None or not api_key.strip():
        return None
    return api_key


def _pgvector_literal(embedding: Sequence[float]) -> str:
    if len(embedding) != EMBEDDING_DIMENSIONS:
        raise ValueError(
            f"Embedding must contain exactly {EMBEDDING_DIMENSIONS} dimensions."
        )

    values: list[str] = []
    for value in embedding:
        if isinstance(value, bool):
            raise TypeError("Embedding values must be finite numbers.")
        numeric_value = float(value)
        if not math.isfinite(numeric_value):
            raise ValueError("Embedding values must be finite numbers.")
        values.append(repr(numeric_value))
    return f"[{','.join(values)}]"


async def lookup_semantic_cache(
    pool: asyncpg.Pool,
    team_id: UUID,
    model_or_policy: str,
    embedding: Sequence[float],
    threshold: float,
) -> Any | None:
    vector = _pgvector_literal(embedding)
    row = await pool.fetchrow(
        """
        SELECT
            response_json,
            1 - (embedding <=> $3::vector) AS similarity
        FROM semantic_cache
        WHERE team_id = $1
          AND model_or_policy = $2
          AND expires_at > NOW()
        ORDER BY embedding <=> $3::vector ASC
        LIMIT 1
        """,
        team_id,
        model_or_policy,
        vector,
    )
    if row is None or float(row["similarity"]) < threshold:
        return None
    return row["response_json"]


async def store_semantic_cache(
    pool: asyncpg.Pool,
    team_id: UUID,
    model_or_policy: str,
    prompt_text: str,
    embedding: Sequence[float],
    response_json: Any,
    ttl_seconds: int,
) -> None:
    if ttl_seconds <= 0:
        raise ValueError("ttl_seconds must be a positive integer.")

    vector = _pgvector_literal(embedding)
    try:
        response_payload = (
            json.loads(response_json)
            if isinstance(response_json, str)
            else response_json
        )
        serialized_response = json.dumps(response_payload)
    except (TypeError, ValueError) as error:
        raise ValueError("response_json must contain valid JSON data.") from error

    await pool.execute(
        """
        INSERT INTO semantic_cache (
            team_id,
            model_or_policy,
            prompt_text,
            embedding,
            response_json,
            expires_at
        )
        VALUES ($1, $2, $3, $4::vector, $5::jsonb, NOW() + ($6 * INTERVAL '1 second'))
        """,
        team_id,
        model_or_policy,
        prompt_text,
        vector,
        serialized_response,
        ttl_seconds,
    )


def is_cacheable(request: ChatCompletionRequest) -> bool:
    return not request.stream and not request.tools
