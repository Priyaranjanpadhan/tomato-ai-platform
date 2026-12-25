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

    def _raise_next_failure(self) -> None:
        if self.failures:
            raise self.failures.pop(0)

    async def complete(
        self, request: ChatCompletionRequest
    ) -> ChatCompletionResponse:
        self.complete_calls += 1
        self.request_models.append(request.model)
        self._raise_next_failure()
        return self.response

    async def stream(
        self, request: ChatCompletionRequest
    ) -> AsyncIterator[dict[str, Any]]:
        self.stream_calls += 1
        self.request_models.append(request.model)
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
