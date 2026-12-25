from collections.abc import Mapping

from redis.asyncio import Redis

from app.config import settings

_redis: Redis | None = None


def get_redis() -> Redis:
    global _redis
    if _redis is None:
        _redis = Redis.from_url(settings.REDIS_URL, decode_responses=True)
    return _redis


async def push_trace_event(
    stream_name: str,
    payload: Mapping[str, str | bytes | int | float],
) -> str:
    return await get_redis().xadd(stream_name, payload)


async def close_redis() -> None:
    global _redis
    if _redis is not None:
        await _redis.aclose()
        _redis = None
