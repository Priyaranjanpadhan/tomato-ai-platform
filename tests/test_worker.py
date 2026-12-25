import json
from uuid import uuid4

import pytest

from app.schemas import (
    ChatCompletionChoice,
    ChatCompletionResponse,
    ChatCompletionResponseMessage,
    ChatCompletionUsage,
)
from app.worker import execute_eval_run, persist_trace_batch
from tests.fakes import FakeProvider, FakeRedis, FakeWorkerPool


def _response(content: str) -> ChatCompletionResponse:
    return ChatCompletionResponse(
        id="chatcmpl-eval",
        created=1,
        model="fake-model",
        choices=[
            ChatCompletionChoice(
                index=0,
                message=ChatCompletionResponseMessage(content=content),
                finish_reason="stop",
            )
        ],
        usage=ChatCompletionUsage(
            prompt_tokens=5,
            completion_tokens=2,
            total_tokens=7,
        ),
    )


@pytest.mark.asyncio
async def test_persist_trace_batch_redacts_and_acknowledges_after_insert() -> None:
    pool = FakeWorkerPool()
    redis = FakeRedis()
    event_id = "1712345678901-0"
    trace_fields = {
        "request_id": "request-1",
        "team_id": str(uuid4()),
        "provider": "groq",
        "model": "fake-model",
        "policy": "auto",
        "status_code": "200",
        "latency_ms": "23",
        "gateway_overhead_ms": "1",
        "prompt_tokens": "4",
        "completion_tokens": "3",
        "cost_inr": "0.001",
        "cache_hit": "false",
        "fallback_used": "false",
        "pii_redacted": "true",
        "redacted_prompt": "email alice@example.com and phone 9876543210",
    }

    await persist_trace_batch(pool, redis, [(event_id, trace_fields)])

    assert len(pool.trace_batches) == 1
    inserted_row = pool.trace_batches[0][1][0]
    assert "[REDACTED_EMAIL]" in inserted_row[15]
    assert "[REDACTED_PHONE]" in inserted_row[15]
    assert redis.acknowledged == [("tomato:traces", "tomato-workers", (event_id,))]


@pytest.mark.asyncio
async def test_execute_eval_run_compares_prompt_versions_by_provider() -> None:
    run_id = uuid4()
    pool = FakeWorkerPool(
        eval_run={
            "id": run_id,
            "prompt_name": "refund",
            "version_a": 1,
            "version_b": 2,
            "status": "queued",
        },
        prompts=[
            {"name": "refund", "version": 1, "template": "A prompt for {{item}}"},
            {"name": "refund", "version": 2, "template": "B prompt for {{item}}"},
        ],
    )
    providers = {
        "groq": FakeProvider(
            "groq",
            _response("approved"),
            responses=[_response("approved"), _response("denied")],
        ),
        "gemini": FakeProvider(
            "gemini",
            _response("approved"),
            responses=[_response("approved"), _response("denied")],
        ),
    }
    fields = {
        "run_id": str(run_id),
        "prompt_name": "refund",
        "version_a": "1",
        "version_b": "2",
        "test_cases": json.dumps(
            [{"variables": {"item": "missing meal"}, "expected_contains": "APPROVED"}]
        ),
    }

    await execute_eval_run(pool, fields, providers)

    assert pool.eval_run is not None
    assert pool.eval_run["status"] == "completed"
    results = json.loads(pool.eval_run["results_json"])
    assert results["summary"]["groq"]["version_a"]["accuracy"] == 1.0
    assert results["summary"]["groq"]["version_b"]["accuracy"] == 0.0
    assert results["summary"]["gemini"]["version_a"]["accuracy"] == 1.0
    assert results["summary"]["gemini"]["version_b"]["accuracy"] == 0.0
    assert results["summary"]["groq"]["version_a"]["total_cost_inr"] > 0
    assert results["cases"][0]["providers"]["groq"]["version_a"]["output"] == (
        "approved"
    )
    assert (
        providers["groq"].requests[0].messages[0].content == "A prompt for missing meal"
    )
