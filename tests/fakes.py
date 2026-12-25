from collections.abc import AsyncIterator, Sequence
from typing import Any

from app.gateway.providers import BaseProvider, ProviderError
from app.schemas import ChatCompletionRequest, ChatCompletionResponse


class FakeProvider(BaseProvider):
    def __init__(
        self,
        provider: str,
        response: ChatCompletionResponse,
        stream_chunks: Sequence[dict[str, Any]] = (),
        failures: Sequence[ProviderError] = (),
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
