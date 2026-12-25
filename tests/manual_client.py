"""Live smoke checks and a 50-request streaming load test for Tomato Gateway."""

import argparse
import asyncio
import json
import math
import os
import time
from collections.abc import Mapping
from typing import Any
from uuid import uuid4

import httpx

CONCURRENT_STREAMS = 50
TRACE_WAIT_SECONDS = 45


def percentile(values: list[float], quantile: float) -> float:
    if not values:
        raise ValueError("Cannot calculate a percentile without observations.")
    ordered = sorted(values)
    rank = max(1, math.ceil(quantile * len(ordered)))
    return ordered[rank - 1]


def _response_json(response: httpx.Response) -> Any:
    try:
        return response.json()
    except ValueError as error:
        excerpt = response.text[:300]
        raise RuntimeError(
            f"Expected a JSON response from {response.request.url}; "
            f"received HTTP {response.status_code}: {excerpt}"
        ) from error


async def _api_json(
    client: httpx.AsyncClient,
    method: str,
    path: str,
    **kwargs: Any,
) -> Any:
    response = await client.request(method, path, **kwargs)
    _raise_for_api_error(response, method, path)
    return _response_json(response)


def _raise_for_api_error(response: httpx.Response, method: str, path: str) -> None:
    if not response.is_error:
        return
    try:
        detail = response.json()
    except ValueError:
        detail = response.text[:300]
    raise RuntimeError(f"{method} {path} failed ({response.status_code}): {detail}")


async def _consume_sse(response: httpx.Response) -> None:
    if not response.headers.get("content-type", "").startswith("text/event-stream"):
        raise RuntimeError("Streaming request did not return an SSE response.")

    saw_done = False
    async for line in response.aiter_lines():
        if not line.startswith("data:"):
            continue
        event_data = line[5:].strip()
        if event_data == "[DONE]":
            saw_done = True
        elif event_data:
            json.loads(event_data)
    if not saw_done:
        raise RuntimeError("SSE response ended without a [DONE] event.")


async def _stream_request(
    client: httpx.AsyncClient,
    api_key: str,
    prompt: str,
    *,
    headers: Mapping[str, str] | None = None,
) -> tuple[float, str | None, str | None]:
    request_headers = {"Authorization": f"Bearer {api_key}", **(headers or {})}
    started = time.perf_counter()
    async with client.stream(
        "POST",
        "/v1/chat/completions",
        headers=request_headers,
        json={
            "model": "auto",
            "stream": True,
            "messages": [{"role": "user", "content": prompt}],
        },
    ) as response:
        if response.is_error:
            await response.aread()
            _raise_for_api_error(response, "POST", "/v1/chat/completions")
        provider = response.headers.get("x-tomato-provider")
        fallback = response.headers.get("x-tomato-fallback")
        await _consume_sse(response)
    elapsed_ms = (time.perf_counter() - started) * 1000
    return elapsed_ms, provider, fallback


async def _load_stream(
    client: httpx.AsyncClient,
    api_key: str,
    index: int,
    mock_provider: bool,
) -> tuple[float, str | None]:
    started = time.perf_counter()
    try:
        await _stream_request(
            client,
            api_key,
            f"Return a short acknowledgement for load-test request {index}.",
            headers=({"X-Tomato-Load-Test-Mock": "true"} if mock_provider else None),
        )
        return (time.perf_counter() - started) * 1000, None
    except (httpx.HTTPError, RuntimeError, json.JSONDecodeError) as error:
        return (time.perf_counter() - started) * 1000, str(error)


async def _team_traces(
    client: httpx.AsyncClient,
    team_id: str,
) -> list[dict[str, Any]]:
    response = await _api_json(
        client,
        "GET",
        "/api/traces",
        params={"team_id": team_id, "limit": 200, "offset": 0},
    )
    items = response.get("items")
    if not isinstance(items, list):
        raise TypeError("GET /api/traces did not return an items list.")
    return items


async def _wait_for_trace(
    client: httpx.AsyncClient,
    team_id: str,
    request_id: str,
) -> dict[str, Any]:
    deadline = time.monotonic() + TRACE_WAIT_SECONDS
    while time.monotonic() < deadline:
        traces = await _team_traces(client, team_id)
        for trace in traces:
            if trace.get("request_id") == request_id:
                return trace
        await asyncio.sleep(0.5)
    raise RuntimeError(
        f"Trace {request_id!r} was not persisted within {TRACE_WAIT_SECONDS}s. "
        "Check that the worker is running."
    )


async def _wait_for_stream_traces(
    client: httpx.AsyncClient,
    team_id: str,
    expected_count: int,
) -> list[dict[str, Any]]:
    deadline = time.monotonic() + TRACE_WAIT_SECONDS
    while time.monotonic() < deadline:
        traces = await _team_traces(client, team_id)
        stream_traces = [
            trace for trace in traces if trace.get("request_id") == "stream"
        ]
        if len(stream_traces) >= expected_count:
            return stream_traces[:expected_count]
        await asyncio.sleep(0.5)
    raise RuntimeError(
        f"Only {len(stream_traces)} of {expected_count} streaming traces were "
        f"persisted within {TRACE_WAIT_SECONDS}s. Check that the worker is running."
    )


async def run_checks(
    base_url: str,
    *,
    skip_load_test: bool = False,
    mock_provider: bool = False,
) -> None:
    # Allow the gateway's two 60-second provider attempts plus response overhead.
    timeout = httpx.Timeout(180.0, connect=10.0)
    limits = httpx.Limits(max_connections=CONCURRENT_STREAMS + 5)
    async with httpx.AsyncClient(
        base_url=base_url.rstrip("/"),
        timeout=timeout,
        limits=limits,
    ) as client:
        team = await _api_json(
            client,
            "POST",
            "/api/eval/team",
            json={
                "name": f"manual-client-{uuid4().hex[:10]}",
                "monthly_budget_inr": 1000,
                "monthly_token_limit": 5_000_000,
                "rpm_limit": 120,
                "default_policy": "auto",
                "cache_ttl_seconds": 3600,
            },
        )
        api_key = team["api_key"]
        team_id = team["team_id"]
        print(f"Created verification team {team['name']} ({team_id}).")

        completion = await _api_json(
            client,
            "POST",
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {api_key}"},
            json={
                "model": "auto",
                "messages": [
                    {"role": "user", "content": "Reply with the word verified."}
                ],
            },
        )
        if not completion.get("choices"):
            raise RuntimeError("Live completion returned no choices.")
        print("Live completion: PASS")

        stream_latency, stream_provider, _ = await _stream_request(
            client,
            api_key,
            "Reply with the word streamed.",
        )
        print(
            "SSE stream: PASS "
            f"(provider={stream_provider or 'unknown'}, "
            f"client_latency={stream_latency:.1f} ms)"
        )

        pii_text = (
            "Phone +91 9876543210, email manual@example.com, Aadhaar "
            "1234-5678-9012, PAN ABCDE1234F. Reply briefly."
        )
        pii_response = await _api_json(
            client,
            "POST",
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {api_key}"},
            json={
                "model": "auto",
                "messages": [{"role": "user", "content": pii_text}],
            },
        )
        pii_trace = await _wait_for_trace(client, team_id, pii_response["id"])
        redacted_prompt = str(pii_trace.get("redacted_prompt") or "")
        redaction_markers = (
            "[REDACTED_PHONE]",
            "[REDACTED_EMAIL]",
            "[REDACTED_AADHAAR]",
            "[REDACTED_PAN]",
        )
        raw_values = (
            "9876543210",
            "manual@example.com",
            "1234-5678-9012",
            "ABCDE1234F",
        )
        if not pii_trace.get("pii_redacted") or any(
            marker not in redacted_prompt for marker in redaction_markers
        ):
            raise RuntimeError(
                "PII redaction was not reflected in the persisted trace."
            )
        if any(raw_value in redacted_prompt for raw_value in raw_values):
            raise RuntimeError("A raw PII test value appeared in the persisted trace.")
        print("PII redaction in persisted trace: PASS")

        cache_prompt = f"Cache verification token {uuid4().hex}; answer briefly."
        cache_request = {
            "model": "auto",
            "messages": [{"role": "user", "content": cache_prompt}],
        }
        first_cache_response = await client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {api_key}"},
            json=cache_request,
        )
        first_cache_response.raise_for_status()
        second_cache_response = await client.post(
            "/v1/chat/completions",
            headers={"Authorization": f"Bearer {api_key}"},
            json=cache_request,
        )
        second_cache_response.raise_for_status()
        if second_cache_response.headers.get("x-tomato-cache") != "HIT":
            raise RuntimeError(
                "Repeated prompt did not return X-Tomato-Cache: HIT "
                f"(received {second_cache_response.headers.get('x-tomato-cache')!r})."
            )
        print("Semantic cache repeated-prompt hit: PASS")

        chaos_response = await client.post(
            "/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {api_key}",
                "X-Tomato-Policy": "cheapest",
                "X-Tomato-Chaos": "fail-provider=groq",
            },
            json={
                "model": "auto",
                "messages": [{"role": "user", "content": "Confirm provider fallback."}],
            },
        )
        _raise_for_api_error(chaos_response, "POST", "/v1/chat/completions")
        chaos_provider = chaos_response.headers.get("x-tomato-provider")
        chaos_fallback = chaos_response.headers.get("x-tomato-fallback")
        if chaos_fallback != "true" or chaos_provider == "groq":
            raise RuntimeError(
                "Chaos fallback was not observed "
                f"(provider={chaos_provider!r}, fallback={chaos_fallback!r})."
            )
        print(f"Groq chaos fallback: PASS (served by {chaos_provider}).")

        if skip_load_test:
            print("50-request streaming load test: SKIPPED (--skip-load-test)")
            return

        provider_mode = "local mock" if mock_provider else "live providers"
        print(
            f"Starting {CONCURRENT_STREAMS} concurrent streaming requests "
            f"({provider_mode})."
        )
        load_results = await asyncio.gather(
            *(
                _load_stream(client, api_key, index, mock_provider)
                for index in range(1, CONCURRENT_STREAMS + 1)
            )
        )
        failures = [error for _, error in load_results if error is not None]
        successful = len(load_results) - len(failures)
        successful_latencies = [
            latency for latency, error in load_results if error is None
        ]
        if successful_latencies:
            print(
                f"Streaming load: {successful}/{CONCURRENT_STREAMS} succeeded; "
                f"p50={percentile(successful_latencies, 0.50):.1f} ms, "
                f"p95={percentile(successful_latencies, 0.95):.1f} ms "
                "(client-observed latency)"
            )
        else:
            print(f"Streaming load: 0/{CONCURRENT_STREAMS} requests succeeded.")
        if failures:
            for failure in failures[:5]:
                print(f"  Request failure: {failure}")

        stream_traces = await _wait_for_stream_traces(
            client,
            team_id,
            successful + 1,
        )
        gateway_overheads = [
            float(trace["gateway_overhead_ms"])
            for trace in stream_traces[:successful]
            if trace.get("gateway_overhead_ms") is not None
        ]
        if gateway_overheads:
            print(
                "Persisted gateway_overhead_ms for load-test streams: "
                f"p50={percentile(gateway_overheads, 0.50):.1f} ms, "
                f"p95={percentile(gateway_overheads, 0.95):.1f} ms "
                f"(n={len(gateway_overheads)})"
            )
        else:
            print("Persisted gateway_overhead_ms: unavailable.")

        if failures:
            raise RuntimeError(
                f"{len(failures)} of {CONCURRENT_STREAMS} load requests failed."
            )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run live Tomato Gateway smoke checks and an optional SSE load test."
    )
    parser.add_argument(
        "--base-url",
        default=os.getenv("TOMATO_BASE_URL", "http://localhost:8000"),
        help="Gateway base URL, such as http://EC2_IP or https://gateway.example.com.",
    )
    parser.add_argument(
        "--skip-load-test",
        action="store_true",
        help="Run live provider smoke checks without the 50 concurrent SSE requests.",
    )
    return parser.parse_args(argv)


def main() -> None:
    arguments = parse_args()
    mock_provider = os.getenv("LOAD_TEST_MOCK_PROVIDER", "false").strip().lower()
    if mock_provider not in {"true", "false"}:
        raise SystemExit("LOAD_TEST_MOCK_PROVIDER must be 'true' or 'false'.")
    asyncio.run(
        run_checks(
            arguments.base_url,
            skip_load_test=arguments.skip_load_test,
            mock_provider=mock_provider == "true",
        )
    )


if __name__ == "__main__":
    main()
