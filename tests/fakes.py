from collections.abc import AsyncGenerator, AsyncIterator, Mapping, Sequence
from contextlib import asynccontextmanager
from typing import Any
from uuid import uuid4

from app.gateway.providers import BaseProvider, ProviderError
from app.schemas import ChatCompletionRequest, ChatCompletionResponse


class FakeProvider(BaseProvider):
    def __init__(
        self,
        provider: str,
        response: ChatCompletionResponse,
        stream_chunks: Sequence[dict[str, Any]] = (),
        failures: Sequence[ProviderError] = (),
        responses: Sequence[ChatCompletionResponse] = (),
    ) -> None:
        super().__init__(
            provider=provider,
            endpoint="https://fake.invalid",
            api_key="fake-key",
            model="fake-model",
        )
        self.provider = provider
        self.response = response
        self.stream_chunks = list(stream_chunks)
        self.failures = list(failures)
        self.responses = list(responses)
        self.complete_calls = 0
        self.stream_calls = 0
        self.request_models: list[str] = []
        self.requests: list[ChatCompletionRequest] = []

    def _raise_next_failure(self) -> None:
        if self.failures:
            raise self.failures.pop(0)

    async def complete(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        self.complete_calls += 1
        self.request_models.append(request.model)
        self.requests.append(request)
        self._raise_next_failure()
        if self.responses:
            return self.responses.pop(0)
        return self.response

    async def stream(
        self, request: ChatCompletionRequest
    ) -> AsyncIterator[dict[str, Any]]:
        self.stream_calls += 1
        self.request_models.append(request.model)
        self.requests.append(request)
        self._raise_next_failure()
        for chunk in self.stream_chunks:
            yield chunk

    async def aclose(self) -> None:
        await super().aclose()


class FakeRedis:
    def __init__(self) -> None:
        self.values: dict[str, str | int] = {}
        self.expirations: dict[str, int] = {}
        self.acknowledged: list[tuple[str, str, tuple[str, ...]]] = []
        self.claim_calls: list[tuple[str, str, str, int, str, int]] = []
        self.stream_entries: list[tuple[str, dict[str, str]]] = []

    async def get(self, key: str) -> str | None:
        value = self.values.get(key)
        return str(value) if value is not None else None

    async def set(
        self,
        key: str,
        value: str,
        ex: int | None = None,
        nx: bool = False,
    ) -> str | None:
        if nx and key in self.values:
            return None
        self.values[key] = value
        if ex is not None:
            self.expirations[key] = ex
        return "OK"

    async def incr(self, key: str) -> int:
        value = int(self.values.get(key, 0)) + 1
        self.values[key] = value
        return value

    async def expire(self, key: str, seconds: int) -> bool:
        if key not in self.values:
            return False
        self.expirations[key] = seconds
        return True

    async def delete(self, *keys: str) -> int:
        deleted = 0
        for key in keys:
            if key in self.values:
                del self.values[key]
                self.expirations.pop(key, None)
                deleted += 1
        return deleted

    async def ping(self) -> bool:
        return True

    async def xack(self, stream: str, group: str, *message_ids: str) -> int:
        self.acknowledged.append((stream, group, message_ids))
        return len(message_ids)

    async def xadd(self, stream: str, fields: Mapping[str, str]) -> str:
        self.stream_entries.append((stream, dict(fields)))
        return f"{len(self.stream_entries)}-0"

    async def xautoclaim(
        self,
        name: str,
        groupname: str,
        consumername: str,
        min_idle_time: int,
        start_id: str,
        count: int,
    ) -> tuple[str, list[tuple[str, dict[str, Any]]], list[str]]:
        self.claim_calls.append(
            (name, groupname, consumername, min_idle_time, start_id, count)
        )
        return "0-0", [], []


class FakeCachePool:
    def __init__(self, fetchrow_result: dict[str, Any] | None = None) -> None:
        self.fetchrow_result = fetchrow_result
        self.fetchrow_calls: list[tuple[str, tuple[Any, ...]]] = []
        self.execute_calls: list[tuple[str, tuple[Any, ...]]] = []

    async def fetchrow(self, query: str, *args: Any) -> dict[str, Any] | None:
        self.fetchrow_calls.append((query, args))
        return self.fetchrow_result

    async def execute(self, query: str, *args: Any) -> str:
        self.execute_calls.append((query, args))
        return "INSERT 0 1"


class FakeGatewayPool:
    def __init__(
        self,
        teams_by_key_hash: dict[str, dict[str, Any]],
        cache_entries: Sequence[dict[str, Any]] = (),
    ) -> None:
        self.teams_by_key_hash = teams_by_key_hash
        self.cache_entries = list(cache_entries)
        self.usage_updates: list[tuple[Any, ...]] = []
        self.cache_writes: list[tuple[Any, ...]] = []

    async def fetchrow(self, query: str, *args: Any) -> dict[str, Any] | None:
        if "FROM api_keys" in query:
            return self.teams_by_key_hash.get(args[0])
        if "FROM semantic_cache" in query:
            team_id, model_or_policy, _embedding = args
            for entry in self.cache_entries:
                if (
                    entry["team_id"] == team_id
                    and entry["model_or_policy"] == model_or_policy
                ):
                    return {
                        "response_json": entry["response_json"],
                        "similarity": entry.get("similarity", 1.0),
                    }
            return None
        raise AssertionError(f"Unexpected fetchrow query: {query}")

    async def execute(self, query: str, *args: Any) -> str:
        if "UPDATE teams" in query:
            self.usage_updates.append(args)
        elif "INSERT INTO semantic_cache" in query:
            self.cache_writes.append(args)
            self.cache_entries.append(
                {
                    "team_id": args[0],
                    "model_or_policy": args[1],
                    "prompt_text": args[2],
                    "response_json": args[4],
                    "similarity": 1.0,
                }
            )
        else:
            raise AssertionError(f"Unexpected execute query: {query}")
        return "OK"


class FakeWorkerPool:
    def __init__(
        self,
        eval_run: dict[str, Any] | None = None,
        prompts: Sequence[dict[str, Any]] = (),
    ) -> None:
        self.eval_run = eval_run
        self.prompts = list(prompts)
        self.trace_batches: list[tuple[str, list[tuple[Any, ...]]]] = []
        self.eval_updates: list[tuple[Any, ...]] = []

    @asynccontextmanager
    async def acquire(self) -> AsyncIterator["FakeWorkerPool"]:
        yield self

    @asynccontextmanager
    async def transaction(self) -> AsyncIterator[None]:
        yield

    async def executemany(
        self,
        query: str,
        args: Sequence[tuple[Any, ...]],
    ) -> None:
        self.trace_batches.append((query, list(args)))

    async def fetchrow(self, query: str, *args: Any) -> dict[str, Any] | None:
        if "UPDATE eval_runs" not in query or self.eval_run is None:
            raise AssertionError(f"Unexpected fetchrow query: {query}")
        if self.eval_run["status"] != "queued" or self.eval_run["id"] != args[0]:
            return None
        self.eval_run["status"] = "running"
        return dict(self.eval_run)

    async def fetch(self, query: str, *args: Any) -> list[dict[str, Any]]:
        if "FROM prompts" not in query:
            raise AssertionError(f"Unexpected fetch query: {query}")
        prompt_name, versions = args
        return [
            prompt
            for prompt in self.prompts
            if prompt["name"] == prompt_name and prompt["version"] in versions
        ]

    async def execute(self, query: str, *args: Any) -> str:
        if "UPDATE eval_runs" not in query or self.eval_run is None:
            raise AssertionError(f"Unexpected execute query: {query}")
        self.eval_run["status"] = args[1]
        self.eval_run["results_json"] = args[2]
        self.eval_updates.append(args)
        return "UPDATE 1"


class FakeTracePool:
    def __init__(
        self,
        traces: Sequence[dict[str, Any]] = (),
        metrics: dict[str, Any] | None = None,
        spend_by_team: Sequence[dict[str, Any]] = (),
    ) -> None:
        self.traces = list(traces)
        self.metrics = metrics or {
            "total_requests": 0,
            "p50_latency_ms": 0,
            "p95_latency_ms": 0,
            "error_rate": 0,
            "cache_hit_rate": 0,
            "fallback_rate": 0,
        }
        self.spend_by_team = list(spend_by_team)
        self.fetch_calls: list[tuple[str, tuple[Any, ...]]] = []

    async def fetch(self, query: str, *args: Any) -> list[dict[str, Any]]:
        self.fetch_calls.append((query, args))
        return self.spend_by_team if "FROM teams" in query else self.traces

    async def fetchrow(self, query: str, *args: Any) -> dict[str, Any]:
        self.fetch_calls.append((query, args))
        return self.metrics


class FakePromptPool:
    def __init__(
        self,
        prompts: Sequence[dict[str, Any]] = (),
        eval_runs: Sequence[dict[str, Any]] = (),
    ) -> None:
        self.prompts = list(prompts)
        self.eval_runs = list(eval_runs)

    @asynccontextmanager
    async def acquire(self) -> AsyncGenerator["FakePromptPool", None]:
        yield self

    @asynccontextmanager
    async def transaction(self) -> AsyncGenerator[None, None]:
        yield

    async def fetchval(self, query: str, *args: Any) -> Any:
        if "pg_advisory_xact_lock" in query:
            return None
        if "MAX(version)" in query:
            name = args[0]
            versions = [
                prompt["version"] for prompt in self.prompts if prompt["name"] == name
            ]
            return max(versions, default=0) + 1
        raise AssertionError(f"Unexpected fetchval query: {query}")

    async def fetchrow(self, query: str, *args: Any) -> dict[str, Any] | None:
        if "INSERT INTO prompts" in query:
            name, version, template = args
            prompt = {
                "id": uuid4(),
                "name": name,
                "version": version,
                "template": template,
                "is_active": False,
                "created_at": None,
            }
            self.prompts.append(prompt)
            return prompt
        if "FROM prompts" in query:
            name, version = args
            return next(
                (
                    prompt
                    for prompt in self.prompts
                    if prompt["name"] == name and prompt["version"] == version
                ),
                None,
            )
        if "INSERT INTO eval_runs" in query:
            name, version_a, version_b = args
            run = {
                "id": uuid4(),
                "prompt_name": name,
                "version_a": version_a,
                "version_b": version_b,
                "status": "queued",
                "results_json": None,
                "created_at": None,
            }
            self.eval_runs.append(run)
            return run
        if "FROM eval_runs" in query:
            run_id = args[0]
            return next(
                (run for run in self.eval_runs if run["id"] == run_id),
                None,
            )
        raise AssertionError(f"Unexpected fetchrow query: {query}")

    async def fetch(self, query: str, *args: Any) -> list[dict[str, Any]]:
        if "FROM prompts" not in query:
            raise AssertionError(f"Unexpected fetch query: {query}")
        if "version = ANY" in query:
            name, versions = args
            return [
                prompt
                for prompt in self.prompts
                if prompt["name"] == name and prompt["version"] in versions
            ]
        return list(self.prompts)

    async def execute(self, query: str, *args: Any) -> str:
        if "UPDATE prompts" in query:
            name, active_version = args
            for prompt in self.prompts:
                if prompt["name"] == name:
                    prompt["is_active"] = prompt["version"] == active_version
            return "UPDATE 1"
        if "UPDATE eval_runs" in query:
            if "status = 'failed'" in query:
                run_id, results = args
                status = "failed"
            else:
                run_id, status, results = args
            run = next(run for run in self.eval_runs if run["id"] == run_id)
            run["status"] = status
            run["results_json"] = results
            return "UPDATE 1"
        raise AssertionError(f"Unexpected execute query: {query}")


class FakeOrderPool:
    def __init__(self, orders: Sequence[dict[str, Any]]) -> None:
        self.orders = {order["order_id"]: dict(order) for order in orders}
        self.fetch_calls: list[tuple[str, tuple[Any, ...]]] = []

    async def fetchrow(self, query: str, *args: Any) -> dict[str, Any] | None:
        self.fetch_calls.append((query, args))
        order_id = args[0]
        if "UPDATE orders" in query:
            order = self.orders.get(order_id)
            if order is None or order["status"] == "refunded":
                return None
            reason = args[1]
            prior_notes = order["issue_notes"]
            refund_note = f"Refund reason: {reason}"
            order["status"] = "refunded"
            order["issue_notes"] = (
                f"{prior_notes}\n{refund_note}" if prior_notes else refund_note
            )
            return dict(order)
        if "FROM orders" in query:
            order = self.orders.get(order_id)
            return dict(order) if order is not None else None
        raise AssertionError(f"Unexpected fetchrow query: {query}")
