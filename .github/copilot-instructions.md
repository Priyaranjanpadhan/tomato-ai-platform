# Tomato AI Platform — Copilot Instructions

## Architecture & Style
- Mirror a clean, flat FastAPI layout: `app/main.py`, `app/config.py`, `app/schemas.py`, `app/db.py`, `app/redis_client.py`, `app/worker.py`, plus feature packages `app/gateway/`, `app/control/`, and `app/agent/`.
- Use Python 3.11+, strict type hints, and Pydantic v2 (`BaseModel`, `BaseSettings` from `pydantic-settings`).
- Use `async`/`await` across all I/O (FastAPI routes, `httpx.AsyncClient`, `asyncpg`, `redis.asyncio`).
- Keep the hot path (`POST /v1/chat/completions`) strictly non-blocking: never write traces synchronously to Postgres; push trace events to Redis Streams (`XADD`) and let `app/worker.py` persist them.
- Never hardcode secrets or API keys; always read from `app/config.py` (`Settings`).
- Format/lint for Ruff (`ruff check`, `ruff format`). Keep functions small, cohesive, and well-commented on non-obvious logic (circuit breaker state transitions, cache isolation, chaos headers).

## Testing Conventions
- Put all unit/integration tests in `tests/`.
- Use `pytest` and `pytest-asyncio`.
- Keep fake providers, fake Redis, and fake DB helpers in `tests/fakes.py` so unit tests run fast without hitting live LLM APIs.

## Hard Requirements to Preserve
- OpenAI-compatible `POST /v1/chat/completions` supporting `stream: true` (SSE) and `tools` / `tool_calls`.
- Respect `X-Tomato-Chaos: fail-provider=<name>` header for deterministic fault injection.
- Never log raw PII (phone, email, Aadhaar, PAN) in traces or console logs.
- Semantic cache lookups and writes MUST always be scoped by `team_id`.