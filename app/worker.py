import asyncio
import json
import logging
import os
import re
import signal
import socket
import time
from collections.abc import Mapping, Sequence
from decimal import Decimal
from typing import Any
from uuid import UUID

import asyncpg
from redis.exceptions import ResponseError

from app.config import settings
from app.db import close_db_pool, get_db_pool, init_db_pool
from app.gateway.guardrails import redact_pii
from app.gateway.providers import (
    PROVIDER_CATALOG,
    BaseProvider,
    GeminiProvider,
    GroqProvider,
    ProviderError,
)
from app.redis_client import close_redis, get_redis
from app.schemas import ChatCompletionMessage, ChatCompletionRequest

TRACE_STREAM = "tomato:traces"
EVAL_STREAM = "tomato:evals"
CONSUMER_GROUP = "tomato-workers"
BATCH_SIZE = 100
READ_BLOCK_MS = 1000
LOGGER = logging.getLogger(__name__)
_PLACEHOLDER_PATTERN = re.compile(r"{{\s*([A-Za-z_][A-Za-z0-9_]*)\s*}}")

_TRACE_INSERT = """
    INSERT INTO traces (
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
        redacted_prompt
    )
    VALUES (
        $1, $2, $3, $4, $5, $6, $7, $8,
        $9, $10, $11, $12, $13, $14, $15, $16
    )
"""


def _decode(value: str | bytes) -> str:
    return value.decode("utf-8") if isinstance(value, bytes) else value


def _stream_fields(
    fields: Mapping[str | bytes, Any],
) -> dict[str, Any]:
    return {_decode(key): value for key, value in fields.items()}


def _required_text(fields: Mapping[str, Any], field: str) -> str:
    value = fields.get(field)
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    if not isinstance(value, str) or not value:
        raise ValueError(f"Trace event is missing a valid {field} field.")
    return value


def _optional_text(fields: Mapping[str, Any], field: str) -> str | None:
    value = fields.get(field)
    if value is None or value == "":
        return None
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    if not isinstance(value, str):
        raise TypeError(f"Trace event has an invalid {field} field.")
    return value


def _as_int(
    fields: Mapping[str, Any],
    field: str,
    default: int | None = None,
) -> int:
    if field not in fields:
        if default is None:
            raise ValueError(f"Trace event is missing a valid {field} field.")
        return default
    value = fields[field]
    try:
        return int(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"Trace event has an invalid {field} field.") from error


def _as_bool(fields: Mapping[str, Any], field: str) -> bool:
    if field not in fields:
        raise ValueError(f"Trace event is missing a valid {field} field.")
    value = fields[field]
    if isinstance(value, bool):
        return value
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    if isinstance(value, str):
        normalized = value.casefold()
        if normalized in {"true", "1"}:
            return True
        if normalized in {"false", "0"}:
            return False
    raise ValueError(f"Trace event has an invalid {field} field.")


def _trace_row(fields: Mapping[str | bytes, Any]) -> tuple[Any, ...]:
    values = _stream_fields(fields)
    team_text = _optional_text(values, "team_id")
    try:
        team_id = UUID(team_text) if team_text is not None else None
        cost_inr = Decimal(_required_text(values, "cost_inr"))
    except (ValueError, ArithmeticError) as error:
        raise ValueError(
            "Trace event has an invalid team_id or cost_inr field."
        ) from error
    if not cost_inr.is_finite():
        raise ValueError("Trace event has an invalid cost_inr field.")

    redacted_prompt = _optional_text(values, "redacted_prompt")
    error_message = _optional_text(values, "error_message")
    if redacted_prompt is not None:
        redacted_prompt, _ = redact_pii(redacted_prompt)
    if error_message is not None:
        error_message, _ = redact_pii(error_message)

    return (
        _required_text(values, "request_id"),
        team_id,
        _required_text(values, "provider"),
        _required_text(values, "model"),
        _required_text(values, "policy"),
        _as_int(values, "status_code"),
        _as_int(values, "latency_ms"),
        _as_int(values, "gateway_overhead_ms", default=0),
        _as_int(values, "prompt_tokens"),
        _as_int(values, "completion_tokens"),
        cost_inr,
        _as_bool(values, "cache_hit"),
        _as_bool(values, "fallback_used"),
        _as_bool(values, "pii_redacted"),
        error_message,
        redacted_prompt,
    )


async def persist_trace_batch(
    pool: asyncpg.Pool,
    redis: Any,
    messages: Sequence[tuple[str | bytes, Mapping[str | bytes, Any]]],
) -> None:
    if not messages:
        return

    rows: list[tuple[Any, ...]] = []
    for message in messages:
        try:
            rows.append(_trace_row(message[1]))
        except (ArithmeticError, TypeError, ValueError):
            LOGGER.error(
                "Discarding malformed trace event %s",
                _decode(message[0]),
            )

    if rows:
        async with pool.acquire() as connection, connection.transaction():
            await connection.executemany(_TRACE_INSERT, rows)

    message_ids = [_decode(message[0]) for message in messages]
    await redis.xack(TRACE_STREAM, CONSUMER_GROUP, *message_ids)
    if rows:
        LOGGER.info("Persisted %d trace events", len(rows))


def _provider_clients() -> dict[str, BaseProvider]:
    providers: dict[str, BaseProvider] = {}
    if settings.GROQ_API_KEY and settings.GROQ_API_KEY.get_secret_value().strip():
        providers["groq"] = GroqProvider()
    if settings.GEMINI_API_KEY and settings.GEMINI_API_KEY.get_secret_value().strip():
        providers["gemini"] = GeminiProvider()
    return providers


def _event_text(fields: Mapping[str, Any], field: str) -> str:
    value = fields.get(field)
    if isinstance(value, bytes):
        value = value.decode("utf-8")
    if not isinstance(value, str) or not value:
        raise ValueError(f"Evaluation event is missing a valid {field} field.")
    return value


def _parse_test_cases(raw: str) -> list[dict[str, Any]]:
    try:
        cases = json.loads(raw)
    except json.JSONDecodeError as error:
        raise ValueError(
            "Evaluation event contains invalid test_cases JSON."
        ) from error
    if not isinstance(cases, list) or not cases:
        raise ValueError("Evaluation event must contain at least one test case.")

    validated_cases: list[dict[str, Any]] = []
    for case in cases:
        if not isinstance(case, dict):
            raise TypeError("Each evaluation test case must be an object.")
        variables = case.get("variables", {})
        expected = case.get("expected_contains")
        if not isinstance(variables, dict) or not all(
            isinstance(key, str) for key in variables
        ):
            raise ValueError("Test case variables must be an object with string keys.")
        if not isinstance(expected, str) or not expected:
            raise ValueError("Each test case requires a non-empty expected_contains.")
        validated_cases.append({"variables": variables, "expected_contains": expected})
    return validated_cases


def _render_template(template: str, variables: Mapping[str, Any]) -> str:
    def replace_placeholder(match: re.Match[str]) -> str:
        variable_name = match.group(1)
        if variable_name not in variables:
            raise ValueError("Prompt template references a missing test variable.")
        value = variables[variable_name]
        return (
            value if isinstance(value, str) else json.dumps(value, ensure_ascii=False)
        )

    return _PLACEHOLDER_PATTERN.sub(replace_placeholder, template)


def _evaluation_cost(
    provider: str,
    prompt_tokens: int,
    completion_tokens: int,
) -> float:
    pricing = PROVIDER_CATALOG[provider]
    return (
        prompt_tokens * pricing["input_cost_inr_per_1m_tokens"]
        + completion_tokens * pricing["output_cost_inr_per_1m_tokens"]
    ) / 1_000_000


async def _evaluate_prompt(
    provider_name: str,
    provider: BaseProvider | None,
    version: int,
    template: str,
    variables: Mapping[str, Any],
    expected_contains: str,
) -> tuple[dict[str, Any], bool]:
    if provider is None:
        return (
            {
                "version": version,
                "output": None,
                "matched": False,
                "latency_ms": 0,
                "cost_inr": 0.0,
                "error": "Provider is not configured.",
            },
            False,
        )

    rendered_prompt = _render_template(template, variables)
    request = ChatCompletionRequest(
        model=PROVIDER_CATALOG[provider_name]["default_model"],
        messages=[ChatCompletionMessage(role="user", content=rendered_prompt)],
    )
    started_at = time.perf_counter()
    try:
        response = await provider.complete(request)
    except ProviderError as error:
        latency_ms = int((time.perf_counter() - started_at) * 1000)
        return (
            {
                "version": version,
                "output": None,
                "matched": False,
                "latency_ms": latency_ms,
                "cost_inr": 0.0,
                "error": error.message,
            },
            False,
        )

    latency_ms = int((time.perf_counter() - started_at) * 1000)
    output = response.choices[0].message.content if response.choices else None
    output = output or ""
    prompt_tokens = response.usage.prompt_tokens
    completion_tokens = response.usage.completion_tokens
    cost_inr = _evaluation_cost(
        provider_name,
        prompt_tokens,
        completion_tokens,
    )
    matched = expected_contains.casefold() in output.casefold()
    return (
        {
            "version": version,
            "output": output,
            "matched": matched,
            "latency_ms": latency_ms,
            "cost_inr": cost_inr,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
        },
        True,
    )


async def execute_eval_run(
    pool: asyncpg.Pool,
    fields: Mapping[str | bytes, Any],
    providers: Mapping[str, BaseProvider],
) -> None:
    event = _stream_fields(fields)
    try:
        run_id = UUID(_event_text(event, "run_id"))
    except ValueError as error:
        raise ValueError("Evaluation event has an invalid run_id.") from error

    run = await pool.fetchrow(
        """
        UPDATE eval_runs
        SET status = 'running'
        WHERE id = $1 AND status = 'queued'
        RETURNING id, prompt_name, version_a, version_b
        """,
        run_id,
    )
    if run is None:
        return

    try:
        prompt_name = str(run["prompt_name"])
        version_a = int(run["version_a"])
        version_b = int(run["version_b"])
        if (
            _event_text(event, "prompt_name") != prompt_name
            or int(_event_text(event, "version_a")) != version_a
            or int(_event_text(event, "version_b")) != version_b
        ):
            raise ValueError("Evaluation event does not match the queued database run.")
        test_cases = _parse_test_cases(_event_text(event, "test_cases"))
        prompt_rows = await pool.fetch(
            """
            SELECT version, template
            FROM prompts
            WHERE name = $1 AND version = ANY($2::int[])
            """,
            prompt_name,
            [version_a, version_b],
        )
        templates = {int(row["version"]): str(row["template"]) for row in prompt_rows}
        if version_a not in templates or version_b not in templates:
            raise ValueError("One or more requested prompt versions do not exist.")

        case_results: list[dict[str, Any]] = []
        all_calls_succeeded = True
        for case_index, test_case in enumerate(test_cases):
            case_result: dict[str, Any] = {
                "case_index": case_index,
                "expected_contains": test_case["expected_contains"],
                "providers": {},
            }
            for provider_name in ("groq", "gemini"):
                provider_results: dict[str, Any] = {}
                for label, version in (
                    ("version_a", version_a),
                    ("version_b", version_b),
                ):
                    result, succeeded = await _evaluate_prompt(
                        provider_name,
                        providers.get(provider_name),
                        version,
                        templates[version],
                        test_case["variables"],
                        test_case["expected_contains"],
                    )
                    provider_results[label] = result
                    all_calls_succeeded = all_calls_succeeded and succeeded
                case_result["providers"][provider_name] = provider_results
            case_results.append(case_result)

        summary: dict[str, Any] = {}
        for provider_name in ("groq", "gemini"):
            summary[provider_name] = {}
            for label in ("version_a", "version_b"):
                results = [
                    case["providers"][provider_name][label] for case in case_results
                ]
                summary[provider_name][label] = {
                    "accuracy": sum(result["matched"] for result in results)
                    / len(results),
                    "mean_latency_ms": sum(result["latency_ms"] for result in results)
                    / len(results),
                    "total_cost_inr": sum(result["cost_inr"] for result in results),
                }
        result_json = json.dumps(
            {"cases": case_results, "summary": summary},
            ensure_ascii=False,
        )
        status = "completed" if all_calls_succeeded else "failed"
    except (KeyError, TypeError, ValueError) as error:
        result_json = json.dumps({"error": str(error)}, ensure_ascii=False)
        status = "failed"

    await pool.execute(
        """
        UPDATE eval_runs
        SET status = $2, results_json = $3::jsonb
        WHERE id = $1
        """,
        run_id,
        status,
        result_json,
    )


async def _ensure_consumer_group(redis: Any, stream: str) -> None:
    try:
        await redis.xgroup_create(
            name=stream,
            groupname=CONSUMER_GROUP,
            id="0",
            mkstream=True,
        )
    except ResponseError as error:
        if "BUSYGROUP" not in str(error):
            raise


async def _consume_streams(
    pool: asyncpg.Pool,
    redis: Any,
    consumer: str,
    providers: Mapping[str, BaseProvider],
    stop_event: asyncio.Event,
) -> None:
    while not stop_event.is_set():
        for stream in (TRACE_STREAM, EVAL_STREAM):
            claimed = await redis.xautoclaim(
                name=stream,
                groupname=CONSUMER_GROUP,
                consumername=consumer,
                min_idle_time=60_000,
                start_id="0-0",
                count=BATCH_SIZE,
            )
            await _process_stream_messages(
                pool,
                redis,
                stream,
                claimed[1],
                providers,
            )

        stream_batches = await redis.xreadgroup(
            groupname=CONSUMER_GROUP,
            consumername=consumer,
            streams={TRACE_STREAM: ">", EVAL_STREAM: ">"},
            count=BATCH_SIZE,
            block=READ_BLOCK_MS,
        )
        for stream_name, messages in stream_batches or ():
            stream = _decode(stream_name)
            await _process_stream_messages(
                pool,
                redis,
                stream,
                messages,
                providers,
            )


async def _process_stream_messages(
    pool: asyncpg.Pool,
    redis: Any,
    stream: str,
    messages: Sequence[tuple[str | bytes, Mapping[str | bytes, Any]]],
    providers: Mapping[str, BaseProvider],
) -> None:
    if stream == TRACE_STREAM:
        await persist_trace_batch(pool, redis, messages)
    elif stream == EVAL_STREAM:
        for message_id, fields in messages:
            try:
                await execute_eval_run(pool, fields, providers)
            except ValueError:
                LOGGER.error(
                    "Discarding malformed evaluation event %s",
                    _decode(message_id),
                )
            await redis.xack(
                EVAL_STREAM,
                CONSUMER_GROUP,
                _decode(message_id),
            )


async def run_worker() -> None:
    stop_event = asyncio.Event()
    loop = asyncio.get_running_loop()
    registered_signals: list[signal.Signals] = []
    for handled_signal in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(handled_signal, stop_event.set)
        registered_signals.append(handled_signal)

    providers: dict[str, BaseProvider] = {}
    try:
        await init_db_pool()
        redis = get_redis()
        providers = _provider_clients()
        await _ensure_consumer_group(redis, TRACE_STREAM)
        await _ensure_consumer_group(redis, EVAL_STREAM)
        consumer = f"{socket.gethostname()}-{os.getpid()}"
        await _consume_streams(
            get_db_pool(),
            redis,
            consumer,
            providers,
            stop_event,
        )
    finally:
        for handled_signal in registered_signals:
            loop.remove_signal_handler(handled_signal)
        try:
            await asyncio.gather(
                *(provider.aclose() for provider in providers.values())
            )
        finally:
            try:
                await close_redis()
            finally:
                await close_db_pool()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    asyncio.run(run_worker())
