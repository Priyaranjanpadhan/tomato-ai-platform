import asyncio
from collections.abc import AsyncIterator, Mapping
from typing import Any, Literal, Protocol

from app.gateway.providers import (
    LOCAL_BENCHMARK_PROVIDER_NAME,
    PROVIDER_CATALOG,
    ChatProvider,
    ProviderCatalogEntry,
    ProviderError,
)
from app.redis_client import get_redis
from app.schemas import ChatCompletionRequest, ChatCompletionResponse

RoutingPolicy = Literal["cheapest", "fastest", "best_quality", "auto"]


class RedisCircuitClient(Protocol):
    async def get(self, key: str) -> str | bytes | None: ...

    async def set(
        self,
        key: str,
        value: str,
        ex: int | None = None,
        nx: bool = False,
    ) -> str | bytes | None: ...

    async def incr(self, key: str) -> int: ...

    async def delete(self, *keys: str) -> int: ...


FAILURE_THRESHOLD = 3
CIRCUIT_COOLDOWN_SECONDS = 30
RETRY_DELAY_SECONDS = 0.2
MAX_RETRIES = 1


def get_provider_candidates(policy: RoutingPolicy) -> list[str]:
    providers = list(PROVIDER_CATALOG.items())
    if policy == "cheapest":
        providers.sort(
            key=lambda item: (
                item[1]["input_cost_inr_per_1m_tokens"]
                + item[1]["output_cost_inr_per_1m_tokens"]
            )
        )
    elif policy == "fastest":
        latency_rank = {"very_fast": 0, "fast": 1}
        providers.sort(key=lambda item: latency_rank[item[1]["latency_tier"]])
    elif policy == "best_quality":
        quality_rank = {"high": 0, "medium": 1}
        providers.sort(key=lambda item: quality_rank[item[1]["quality_tier"]])
    elif policy == "auto":
        costs = {
            name: entry["input_cost_inr_per_1m_tokens"]
            + entry["output_cost_inr_per_1m_tokens"]
            for name, entry in providers
        }
        min_cost = min(costs.values())
        cost_range = max(costs.values()) - min_cost
        latency_rank = {"very_fast": 0.0, "fast": 1.0}

        def score(item: tuple[str, ProviderCatalogEntry]) -> float:
            name, entry = item
            cost_score = (costs[name] - min_cost) / cost_range if cost_range else 0.0
            return (cost_score + latency_rank[entry["latency_tier"]]) / 2

        providers.sort(key=score)
    else:
        raise ValueError(f"Unknown routing policy: {policy}")
    return [name for name, _ in providers]


class GatewayRouter:
    def __init__(
        self,
        providers: Mapping[str, ChatProvider],
        redis_client: RedisCircuitClient | None = None,
    ) -> None:
        self.providers = dict(providers)
        self._redis_client = redis_client

    def _redis(self) -> RedisCircuitClient:
        if self._redis_client is not None:
            return self._redis_client
        return get_redis()

    async def _provider_available(self, provider: str) -> bool:
        redis = self._redis()
        open_key = f"cb:open:{provider}"
        if await redis.get(open_key) is not None:
            return False

        failure_count = await redis.get(f"cb:fail:{provider}")
        if failure_count is None or int(failure_count) < FAILURE_THRESHOLD:
            return True

        probe_claimed = await redis.set(
            open_key,
            "half-open",
            ex=CIRCUIT_COOLDOWN_SECONDS,
            nx=True,
        )
        return probe_claimed is not None

    async def _record_failure(self, provider: str) -> None:
        failures = await self._redis().incr(f"cb:fail:{provider}")
        if failures >= FAILURE_THRESHOLD:
            await self._redis().set(
                f"cb:open:{provider}",
                "open",
                ex=CIRCUIT_COOLDOWN_SECONDS,
            )

    async def _record_success(self, provider: str) -> None:
        await self._redis().delete(
            f"cb:fail:{provider}",
            f"cb:open:{provider}",
        )

    @staticmethod
    def _chaos_target(chaos_header: str | None) -> str | None:
        if chaos_header is None:
            return None
        directive, separator, provider = chaos_header.partition("=")
        if separator and directive.strip() == "fail-provider" and provider.strip():
            return provider.strip()
        return None

    @staticmethod
    def _chaos_error(provider: str) -> ProviderError:
        return ProviderError(
            provider=provider,
            status_code=None,
            message="Provider failure injected by X-Tomato-Chaos.",
            retryable=True,
        )

    async def _retry_after_failure(
        self,
        provider: str,
        error: ProviderError,
        attempt: int,
    ) -> bool:
        if not error.retryable:
            return False

        await self._record_failure(provider)
        if attempt >= MAX_RETRIES or not await self._provider_available(provider):
            return False

        await asyncio.sleep(RETRY_DELAY_SECONDS * (2**attempt))
        return True

    def _candidates(self, policy: RoutingPolicy) -> list[str]:
        candidates = [
            provider
            for provider in get_provider_candidates(policy)
            if provider in self.providers
        ]
        if not candidates:
            raise ProviderError(
                provider="router",
                status_code=None,
                message="No providers are configured for this routing policy.",
                retryable=False,
            )
        return candidates

    @staticmethod
    def _request_for_provider(
        request: ChatCompletionRequest, provider: str
    ) -> ChatCompletionRequest:
        if request.model == "auto":
            return request.model_copy(
                update={"model": PROVIDER_CATALOG[provider]["default_model"]}
            )
        return request

    async def route_chat_completion(
        self,
        request: ChatCompletionRequest,
        policy: RoutingPolicy = "auto",
        chaos_header: str | None = None,
        use_local_benchmark_provider: bool = False,
    ) -> (
        tuple[ChatCompletionResponse, str, bool]
        | tuple[AsyncIterator[dict[str, Any]], str, bool]
    ):
        if use_local_benchmark_provider:
            provider = self.providers.get(LOCAL_BENCHMARK_PROVIDER_NAME)
            if provider is None:
                raise ProviderError(
                    provider=LOCAL_BENCHMARK_PROVIDER_NAME,
                    status_code=503,
                    message="The local benchmark provider is not configured.",
                    retryable=False,
                )
            provider_request = request.model_copy(update={"model": provider.model})
            if request.stream:
                return provider.stream(provider_request), provider.provider, False
            return await provider.complete(provider_request), provider.provider, False

        if request.stream:
            return await self.stream(request, policy, chaos_header)
        return await self.complete(request, policy, chaos_header)

    async def complete(
        self,
        request: ChatCompletionRequest,
        policy: RoutingPolicy = "auto",
        chaos_header: str | None = None,
    ) -> tuple[ChatCompletionResponse, str, bool]:
        candidates = self._candidates(policy)
        chaos_target = self._chaos_target(chaos_header)
        last_error: ProviderError | None = None

        for index, provider_name in enumerate(candidates):
            if not await self._provider_available(provider_name):
                continue

            provider = self.providers[provider_name]
            provider_request = self._request_for_provider(request, provider_name)
            for attempt in range(MAX_RETRIES + 1):
                try:
                    if provider_name == chaos_target:
                        raise self._chaos_error(provider_name)
                    response = await provider.complete(provider_request)
                except ProviderError as error:
                    if not error.retryable:
                        raise
                    last_error = error
                    if await self._retry_after_failure(provider_name, error, attempt):
                        continue
                    break
                else:
                    await self._record_success(provider_name)
                    return response, provider_name, index > 0

        if last_error is not None:
            raise last_error
        raise ProviderError(
            provider="router",
            status_code=None,
            message="No healthy providers are currently available.",
            retryable=True,
        )

    async def stream(
        self,
        request: ChatCompletionRequest,
        policy: RoutingPolicy = "auto",
        chaos_header: str | None = None,
    ) -> tuple[AsyncIterator[dict[str, Any]], str, bool]:
        candidates = self._candidates(policy)
        chaos_target = self._chaos_target(chaos_header)
        last_error: ProviderError | None = None

        for index, provider_name in enumerate(candidates):
            if not await self._provider_available(provider_name):
                continue

            provider = self.providers[provider_name]
            provider_request = self._request_for_provider(request, provider_name)
            for attempt in range(MAX_RETRIES + 1):
                source = provider.stream(provider_request)
                try:
                    if provider_name == chaos_target:
                        raise self._chaos_error(provider_name)
                    first_chunk = await anext(source)
                except StopAsyncIteration:
                    await self._record_success(provider_name)
                    return source, provider_name, index > 0
                except ProviderError as error:
                    if not error.retryable:
                        raise
                    last_error = error
                    if await self._retry_after_failure(provider_name, error, attempt):
                        continue
                    break

                return (
                    self._track_stream(provider_name, source, first_chunk),
                    provider_name,
                    index > 0,
                )

        if last_error is not None:
            raise last_error
        raise ProviderError(
            provider="router",
            status_code=None,
            message="No healthy providers are currently available.",
            retryable=True,
        )

    async def _track_stream(
        self,
        provider: str,
        source: AsyncIterator[dict[str, Any]],
        first_chunk: dict[str, Any],
    ) -> AsyncIterator[dict[str, Any]]:
        try:
            yield first_chunk
            async for chunk in source:
                yield chunk
        except ProviderError as error:
            if error.retryable:
                await self._record_failure(provider)
            raise
        else:
            await self._record_success(provider)
