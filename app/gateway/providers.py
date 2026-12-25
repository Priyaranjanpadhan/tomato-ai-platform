import json
import time
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator
from typing import Any, Literal, Protocol, TypedDict
from uuid import uuid4

import httpx
from pydantic import SecretStr, ValidationError

from app.config import (
    GEMINI_PRICING_INR_PER_1M_TOKENS,
    GROQ_PRICING_INR_PER_1M_TOKENS,
    settings,
)
from app.schemas import (
    ChatCompletionChoice,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatCompletionResponseMessage,
    ChatCompletionUsage,
)

GROQ_ENDPOINT = "https://api.groq.com/openai/v1/chat/completions"
GEMINI_ENDPOINT = (
    "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
)
GEMINI_DEFAULT_MODEL = "gemini-3.5-flash-lite"
GROQ_DEFAULT_MODEL = "openai/gpt-oss-20b"
LOCAL_BENCHMARK_PROVIDER_NAME = "local-mock"


class ChatProvider(Protocol):
    provider: str
    model: str

    async def complete(
        self, request: ChatCompletionRequest
    ) -> ChatCompletionResponse: ...

    def stream(
        self, request: ChatCompletionRequest
    ) -> AsyncIterator[dict[str, Any]]: ...

    async def aclose(self) -> None: ...


class ProviderError(Exception):
    def __init__(
        self,
        provider: str,
        status_code: int | None,
        message: str,
        retryable: bool = True,
    ) -> None:
        self.provider = provider
        self.status_code = status_code
        self.message = message
        self.retryable = retryable
        status = f" (HTTP {status_code})" if status_code is not None else ""
        super().__init__(f"{provider} provider error{status}: {message}")


class ProviderCatalogEntry(TypedDict):
    default_model: str
    latency_tier: Literal["very_fast", "fast"]
    quality_tier: Literal["medium", "high"]
    input_cost_inr_per_1m_tokens: float
    output_cost_inr_per_1m_tokens: float


PROVIDER_CATALOG: dict[str, ProviderCatalogEntry] = {
    "gemini": {
        "default_model": GEMINI_DEFAULT_MODEL,
        "latency_tier": "fast",
        "quality_tier": "high",
        "input_cost_inr_per_1m_tokens": GEMINI_PRICING_INR_PER_1M_TOKENS[
            GEMINI_DEFAULT_MODEL
        ]["input"],
        "output_cost_inr_per_1m_tokens": GEMINI_PRICING_INR_PER_1M_TOKENS[
            GEMINI_DEFAULT_MODEL
        ]["output"],
    },
    "groq": {
        "default_model": GROQ_DEFAULT_MODEL,
        "latency_tier": "very_fast",
        "quality_tier": "medium",
        "input_cost_inr_per_1m_tokens": GROQ_PRICING_INR_PER_1M_TOKENS[
            GROQ_DEFAULT_MODEL
        ]["input"],
        "output_cost_inr_per_1m_tokens": GROQ_PRICING_INR_PER_1M_TOKENS[
            GROQ_DEFAULT_MODEL
        ]["output"],
    },
}


class BaseProvider(ABC):
    def __init__(
        self,
        provider: str,
        endpoint: str,
        api_key: SecretStr | str | None,
        model: str,
        client: httpx.AsyncClient | None = None,
        timeout: float = 60.0,
    ) -> None:
        if isinstance(api_key, SecretStr):
            api_key = api_key.get_secret_value()
        if not api_key:
            raise ValueError(f"An API key is required to initialize {provider}.")

        self.provider = provider
        self.endpoint = endpoint
        self.model = model
        self._headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(timeout=timeout)

    @abstractmethod
    async def complete(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        raise NotImplementedError

    @abstractmethod
    def stream(
        self, request: ChatCompletionRequest
    ) -> AsyncIterator[dict[str, Any]]:
        raise NotImplementedError

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    def _request_payload(
        self, request: ChatCompletionRequest, *, streaming: bool
    ) -> dict[str, Any]:
        payload = request.model_dump(exclude_none=True)
        payload["model"] = request.model or self.model
        payload["stream"] = streaming
        return payload

    def _http_error(self, status_code: int) -> ProviderError:
        return ProviderError(
            provider=self.provider,
            status_code=status_code,
            message="The provider rejected the request.",
            retryable=status_code == 429 or status_code >= 500,
        )

    def _request_error(self, exc: httpx.RequestError) -> ProviderError:
        if isinstance(exc, httpx.TimeoutException):
            message = "The provider request timed out."
        else:
            message = "The provider request could not be completed."
        return ProviderError(
            provider=self.provider,
            status_code=None,
            message=message,
            retryable=True,
        )

    def _parse_chunk(
        self, event_data: str, status_code: int
    ) -> tuple[dict[str, Any] | None, bool]:
        if event_data == "[DONE]":
            return None, True

        try:
            chunk = json.loads(event_data)
        except json.JSONDecodeError as exc:
            raise ProviderError(
                self.provider,
                status_code,
                "The provider returned an invalid SSE event.",
                retryable=False,
            ) from exc

        if not isinstance(chunk, dict):
            raise ProviderError(
                self.provider,
                status_code,
                "The provider returned an invalid SSE event.",
                retryable=False,
            )
        if "error" in chunk:
            raise ProviderError(
                self.provider,
                status_code,
                "The provider returned an error event.",
                retryable=False,
            )
        return chunk, False

    async def _stream_chunks(
        self, request: ChatCompletionRequest
    ) -> AsyncIterator[dict[str, Any]]:
        headers = {**self._headers, "Accept": "text/event-stream"}
        try:
            async with self._client.stream(
                "POST",
                self.endpoint,
                headers=headers,
                json=self._request_payload(request, streaming=True),
            ) as response:
                if not response.is_success:
                    raise self._http_error(response.status_code)

                event_data: list[str] = []
                async for line in response.aiter_lines():
                    if line == "":
                        if event_data:
                            chunk, finished = self._parse_chunk(
                                "\n".join(event_data), response.status_code
                            )
                            event_data.clear()
                            if finished:
                                return
                            if chunk is not None:
                                yield chunk
                    elif line.startswith("data:"):
                        event_data.append(line[5:].removeprefix(" "))

                if event_data:
                    chunk, finished = self._parse_chunk(
                        "\n".join(event_data), response.status_code
                    )
                    if not finished and chunk is not None:
                        yield chunk
        except httpx.RequestError as exc:
            raise self._request_error(exc) from exc

    async def _complete(
        self, request: ChatCompletionRequest
    ) -> ChatCompletionResponse:
        try:
            response = await self._client.post(
                self.endpoint,
                headers=self._headers,
                json=self._request_payload(request, streaming=False),
            )
        except httpx.RequestError as exc:
            raise self._request_error(exc) from exc

        if not response.is_success:
            raise self._http_error(response.status_code)

        try:
            body = response.json()
        except ValueError as exc:
            raise ProviderError(
                self.provider,
                response.status_code,
                "The provider returned invalid JSON.",
                retryable=False,
            ) from exc

        if isinstance(body, dict) and "error" in body:
            raise ProviderError(
                self.provider,
                response.status_code,
                "The provider returned an error response.",
                retryable=False,
            )

        try:
            return ChatCompletionResponse.model_validate(body)
        except ValidationError as exc:
            raise ProviderError(
                self.provider,
                response.status_code,
                "The provider returned an invalid chat completion.",
                retryable=False,
            ) from exc


class GroqProvider(BaseProvider):
    def __init__(
        self,
        api_key: SecretStr | str | None = None,
        *,
        model: str = GROQ_DEFAULT_MODEL,
        client: httpx.AsyncClient | None = None,
        timeout: float = 60.0,
    ) -> None:
        super().__init__(
            provider="groq",
            endpoint=GROQ_ENDPOINT,
            api_key=api_key if api_key is not None else settings.GROQ_API_KEY,
            model=model,
            client=client,
            timeout=timeout,
        )

    async def complete(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        return await self._complete(request)

    async def stream(
        self, request: ChatCompletionRequest
    ) -> AsyncIterator[dict[str, Any]]:
        async for chunk in self._stream_chunks(request):
            yield chunk


class GeminiProvider(BaseProvider):
    def __init__(
        self,
        api_key: SecretStr | str | None = None,
        *,
        model: str = GEMINI_DEFAULT_MODEL,
        client: httpx.AsyncClient | None = None,
        timeout: float = 60.0,
    ) -> None:
        super().__init__(
            provider="gemini",
            endpoint=GEMINI_ENDPOINT,
            api_key=api_key if api_key is not None else settings.GEMINI_API_KEY,
            model=model,
            client=client,
            timeout=timeout,
        )

    async def complete(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        return await self._complete(request)

    async def stream(
        self, request: ChatCompletionRequest
    ) -> AsyncIterator[dict[str, Any]]:
        async for chunk in self._stream_chunks(request):
            yield chunk


class LocalBenchmarkProvider:
    provider = LOCAL_BENCHMARK_PROVIDER_NAME
    model = LOCAL_BENCHMARK_PROVIDER_NAME

    @staticmethod
    def _usage(request: ChatCompletionRequest) -> ChatCompletionUsage:
        content_length = sum(
            len(message.content)
            for message in request.messages
            if isinstance(message.content, str)
        )
        prompt_tokens = max(1, (content_length + 3) // 4)
        completion_tokens = 3
        return ChatCompletionUsage(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
        )

    async def complete(self, request: ChatCompletionRequest) -> ChatCompletionResponse:
        usage = self._usage(request)
        return ChatCompletionResponse(
            id=f"chatcmpl-{uuid4().hex}",
            created=int(time.time()),
            model=self.model,
            choices=[
                ChatCompletionChoice(
                    index=0,
                    message=ChatCompletionResponseMessage(
                        content="Local benchmark response."
                    ),
                    finish_reason="stop",
                )
            ],
            usage=usage,
        )

    async def stream(
        self, request: ChatCompletionRequest
    ) -> AsyncIterator[dict[str, Any]]:
        response_id = f"chatcmpl-{uuid4().hex}"
        created = int(time.time())
        for content in ("Local ", "benchmark ", "response."):
            yield {
                "id": response_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": self.model,
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": content},
                        "finish_reason": None,
                    }
                ],
            }
        yield {
            "id": response_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": self.model,
            "choices": [],
            "usage": self._usage(request).model_dump(mode="json"),
        }

    async def aclose(self) -> None:
        return None
