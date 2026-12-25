import asyncio
import json
import math
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any

import asyncpg
import httpx
from fastapi import Depends, FastAPI, Header, HTTPException, Request, Response
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse

from app.agent.graph import run_refund_agent
from app.agent.llm import get_gateway_client
from app.agent.state import RefundAgentRequest, RefundAgentResponse
from app.config import settings
from app.control.eval_hooks import router as eval_router
from app.control.prompts import router as prompts_router
from app.control.teams import (
    authenticate_api_key,
    check_rpm_limit,
    check_team_budget,
    record_team_usage,
)
from app.control.traces import router as traces_router
from app.db import close_db_pool, get_db_pool, init_db_pool
from app.gateway.cache import (
    get_embedding,
    is_cacheable,
    lookup_semantic_cache,
    semantic_cache_key,
    store_semantic_cache,
)
from app.gateway.guardrails import (
    check_blocked_topics,
    redact_messages,
    redact_pii,
    validate_json_response,
)
from app.gateway.providers import (
    LOCAL_BENCHMARK_PROVIDER_NAME,
    PROVIDER_CATALOG,
    ChatProvider,
    GeminiProvider,
    GroqProvider,
    LocalBenchmarkProvider,
    ProviderError,
)
from app.gateway.router import GatewayRouter, RoutingPolicy
from app.redis_client import close_redis, get_redis, push_trace_event
from app.schemas import (
    ChatCompletionMessage,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatCompletionUsage,
)


def _build_gateway_router() -> GatewayRouter:
    providers: dict[str, ChatProvider] = {}
    if settings.GEMINI_API_KEY and settings.GEMINI_API_KEY.get_secret_value().strip():
        providers["gemini"] = GeminiProvider()
    if settings.GROQ_API_KEY and settings.GROQ_API_KEY.get_secret_value().strip():
        providers["groq"] = GroqProvider()
    if settings.LOAD_TEST_MOCK_PROVIDER:
        providers[LOCAL_BENCHMARK_PROVIDER_NAME] = LocalBenchmarkProvider()
    return GatewayRouter(providers)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    try:
        await init_db_pool()
        await get_redis().ping()
        yield
    finally:
        try:
            await close_redis()
        finally:
            try:
                await close_db_pool()
            finally:
                await asyncio.gather(
                    *(
                        provider.aclose()
                        for provider in app.state.gateway_router.providers.values()
                    )
                )


app = FastAPI(lifespan=lifespan)
app.state.gateway_router = _build_gateway_router()
app.include_router(eval_router)
app.include_router(prompts_router)
app.include_router(traces_router)
FRONTEND_INDEX = Path(__file__).resolve().parent.parent / "frontend" / "index.html"


@app.exception_handler(ProviderError)
async def handle_provider_error(
    _request: Request, error: ProviderError
) -> JSONResponse:
    status_code = (
        error.status_code
        if error.status_code is not None and 400 <= error.status_code < 600
        else 503
    )
    return JSONResponse(
        status_code=status_code,
        content={
            "error": {
                "message": error.message,
                "type": "provider_error",
                "provider": error.provider,
            }
        },
    )


@app.get("/health")
async def health() -> dict[str, str]:
    await get_db_pool().fetchval("SELECT 1")
    await get_redis().ping()
    return {"status": "ok"}


@app.get("/", include_in_schema=False)
async def admin_dashboard() -> FileResponse:
    return FileResponse(FRONTEND_INDEX)


@app.post("/api/agent/refund", response_model=RefundAgentResponse)
async def refund_resolution(
    request: RefundAgentRequest,
    pool: Annotated[asyncpg.Pool, Depends(get_db_pool)],
    gateway_client: Annotated[httpx.AsyncClient, Depends(get_gateway_client)],
    authorization: Annotated[str | None, Header()] = None,
) -> RefundAgentResponse:
    if authorization is None:
        raise HTTPException(
            status_code=401,
            detail={"error": "invalid_api_key"},
            headers={"WWW-Authenticate": "Bearer"},
        )
    return await run_refund_agent(
        customer_message=request.customer_message,
        authorization=authorization,
        pool=pool,
        gateway_client=gateway_client,
        gateway_base_url=settings.GATEWAY_BASE_URL,
    )


@app.post("/v1/chat/completions", response_model=ChatCompletionResponse)
async def chat_completions(
    chat_request: ChatCompletionRequest,
    response: Response,
    http_request: Request,
    authorization: Annotated[str | None, Header()] = None,
    chaos_header: Annotated[str | None, Header(alias="X-Tomato-Chaos")] = None,
    policy: Annotated[RoutingPolicy, Header(alias="X-Tomato-Policy")] = "auto",
    load_test_mock_header: Annotated[
        str | None, Header(alias="X-Tomato-Load-Test-Mock")
    ] = None,
) -> ChatCompletionResponse | StreamingResponse:
    started_at = time.perf_counter()
    pool = get_db_pool()
    team = await authenticate_api_key(authorization, pool)
    use_local_benchmark_provider = load_test_mock_header is not None
    if use_local_benchmark_provider:
        if not settings.LOAD_TEST_MOCK_PROVIDER:
            raise HTTPException(
                status_code=403,
                detail={"error": "load_test_mock_provider_disabled"},
            )
        if load_test_mock_header.strip().lower() != "true":
            raise HTTPException(
                status_code=400,
                detail={"error": "invalid_load_test_mock_header"},
            )
        if (
            not chat_request.stream
            or chat_request.tools
            or chat_request.response_format is not None
        ):
            raise HTTPException(
                status_code=400,
                detail={"error": "load_test_mock_requires_plain_stream"},
            )
    redis = get_redis()
    await check_rpm_limit(redis, team["api_key_hash"], int(team["rpm_limit"]))
    check_team_budget(team)

    check_blocked_topics(chat_request.messages, team["blocked_topics"])
    redacted_messages, pii_redacted = redact_messages(chat_request.messages)
    safe_request = chat_request.model_copy(
        update={
            "messages": [
                ChatCompletionMessage.model_validate(message)
                for message in redacted_messages
            ]
        }
    )
    serialized_request = json.dumps(
        safe_request.model_dump(mode="json", exclude_none=True),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    redacted_prompt, context_pii_redacted = redact_pii(serialized_request)
    pii_redacted = pii_redacted or context_pii_redacted

    selected_policy: RoutingPolicy = policy
    if policy == "auto":
        selected_policy = team["default_policy"]
    model_or_policy = (
        safe_request.model if safe_request.model != "auto" else selected_policy
    )
    cacheable = is_cacheable(safe_request)
    cache_embedding: list[float] | None = None
    cache_key = semantic_cache_key(model_or_policy, settings)
    if cacheable:
        response.headers["X-Tomato-Cache"] = "MISS"
        cache_embedding = await get_embedding(redacted_prompt, settings)
        cached_response = await lookup_semantic_cache(
            pool,
            team["id"],
            cache_key,
            cache_embedding,
            float(team["cache_similarity_threshold"]),
        )
        if cached_response is not None:
            completion = _cached_completion(cached_response)
            response.headers["X-Tomato-Cache"] = "HIT"
            cache_latency_ms = _elapsed_ms(started_at)
            await _push_success_trace(
                team_id=str(team["id"]),
                completion=completion,
                provider="cache",
                policy=selected_policy,
                fallback_used=False,
                prompt_tokens=0,
                completion_tokens=0,
                cost_inr=0.0,
                pii_redacted=pii_redacted,
                cache_hit=True,
                redacted_prompt=redacted_prompt,
                latency_ms=cache_latency_ms,
                gateway_overhead_ms=cache_latency_ms,
            )
            return completion

    gateway_router: GatewayRouter = http_request.app.state.gateway_router
    provider_elapsed_ms = 0.0
    provider_call_started_at = time.perf_counter()
    (
        routed_response,
        provider_used,
        fallback_used,
    ) = await gateway_router.route_chat_completion(
        safe_request,
        policy=selected_policy,
        chaos_header=chaos_header,
        use_local_benchmark_provider=use_local_benchmark_provider,
    )
    provider_elapsed_ms += (time.perf_counter() - provider_call_started_at) * 1000
    response_format = (
        safe_request.response_format.model_dump(exclude_none=True)
        if safe_request.response_format is not None
        else None
    )
    if safe_request.stream:
        if isinstance(routed_response, ChatCompletionResponse):
            raise TypeError("Streaming route returned a non-streaming response.")
        chunks = routed_response
        stream_completion: ChatCompletionResponse | None = None
        stream_cost_override: float | None = None
        stream_buffered = False

        if response_format is not None and response_format.get("type") in {
            "json_object",
            "json_schema",
        }:
            buffering_started_at = time.perf_counter()
            buffered_chunks = [chunk async for chunk in chunks]
            provider_elapsed_ms += (time.perf_counter() - buffering_started_at) * 1000
            stream_buffered = True
            initial_prompt_tokens, initial_completion_tokens = _stream_usage(
                buffered_chunks
            )
            streamed_content = _stream_content(buffered_chunks)
            valid_json, validation_error = validate_json_response(
                streamed_content,
                response_format,
            )
            if not valid_json:
                if validation_error is None:
                    raise RuntimeError(
                        "JSON validation failed without an error reason."
                    )
                repair_request, response_pii_redacted = _make_repair_request(
                    safe_request,
                    streamed_content,
                    validation_error,
                    stream=False,
                )
                pii_redacted = pii_redacted or response_pii_redacted
                repair_started_at = time.perf_counter()
                (
                    repaired_response,
                    repair_provider,
                    repair_fallback,
                ) = await gateway_router.route_chat_completion(
                    repair_request,
                    policy=selected_policy,
                    chaos_header=chaos_header,
                )
                provider_elapsed_ms += (time.perf_counter() - repair_started_at) * 1000
                if not isinstance(repaired_response, ChatCompletionResponse):
                    raise TypeError("JSON repair route returned a stream.")
                repaired_valid, repair_error = _validate_completion(
                    repaired_response,
                    response_format,
                )
                if not repaired_valid:
                    raise HTTPException(
                        status_code=502,
                        detail={
                            "error": "invalid_json_response",
                            "reason": repair_error
                            or "The repaired response was invalid.",
                        },
                    )

                total_prompt_tokens = (
                    initial_prompt_tokens + repaired_response.usage.prompt_tokens
                )
                total_completion_tokens = (
                    initial_completion_tokens
                    + repaired_response.usage.completion_tokens
                )
                stream_completion = repaired_response.model_copy(
                    update={
                        "usage": ChatCompletionUsage(
                            prompt_tokens=total_prompt_tokens,
                            completion_tokens=total_completion_tokens,
                            total_tokens=total_prompt_tokens + total_completion_tokens,
                        )
                    }
                )
                stream_cost_override = _estimate_cost(
                    provider_used,
                    initial_prompt_tokens,
                    initial_completion_tokens,
                ) + _estimate_cost(
                    repair_provider,
                    repaired_response.usage.prompt_tokens,
                    repaired_response.usage.completion_tokens,
                )
                provider_used = repair_provider
                fallback_used = fallback_used or repair_fallback
                chunks = _iter_chunks([_completion_as_stream_chunk(stream_completion)])
            else:
                chunks = _iter_chunks(buffered_chunks)

        async def measure_provider_stream(
            source: AsyncIterator[dict[str, Any]],
        ) -> AsyncIterator[dict[str, Any]]:
            nonlocal provider_elapsed_ms
            iterator = source.__aiter__()
            while True:
                chunk_started_at = time.perf_counter()
                try:
                    chunk = await anext(iterator)
                except StopAsyncIteration:
                    return
                provider_elapsed_ms += (time.perf_counter() - chunk_started_at) * 1000
                yield chunk

        if not stream_buffered:
            chunks = measure_provider_stream(chunks)

        async def finalize_stream(
            prompt_tokens: int,
            completion_tokens: int,
        ) -> None:
            cost_inr = (
                stream_cost_override
                if stream_cost_override is not None
                else _estimate_cost(provider_used, prompt_tokens, completion_tokens)
            )
            await record_team_usage(
                pool,
                team["id"],
                cost_inr,
                prompt_tokens + completion_tokens,
            )
            latency_ms = _elapsed_ms(started_at)
            await _push_success_trace(
                team_id=str(team["id"]),
                completion=stream_completion,
                provider=provider_used,
                policy=selected_policy,
                fallback_used=fallback_used,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                cost_inr=cost_inr,
                pii_redacted=pii_redacted,
                cache_hit=False,
                redacted_prompt=redacted_prompt,
                latency_ms=latency_ms,
                gateway_overhead_ms=_gateway_overhead_ms(
                    started_at,
                    provider_elapsed_ms,
                ),
            )

        headers = {
            "X-Tomato-Provider": provider_used,
            "X-Tomato-Fallback": str(fallback_used).lower(),
            "X-Tomato-Cache": "BYPASS",
        }
        return StreamingResponse(
            _format_sse(chunks, finalize_stream),
            media_type="text/event-stream",
            headers=headers,
        )

    if not isinstance(routed_response, ChatCompletionResponse):
        raise TypeError("Non-streaming route returned a stream.")
    completion = routed_response
    valid_json, validation_error = _validate_completion(
        completion,
        response_format,
    )
    total_prompt_tokens = completion.usage.prompt_tokens
    total_completion_tokens = completion.usage.completion_tokens
    total_cost_inr = _estimate_cost(
        provider_used,
        total_prompt_tokens,
        total_completion_tokens,
    )

    if not valid_json:
        if validation_error is None:
            raise RuntimeError("JSON validation failed without an error reason.")
        invalid_content = (
            completion.choices[0].message.content if completion.choices else ""
        )
        repair_request, response_pii_redacted = _make_repair_request(
            safe_request,
            invalid_content or "",
            validation_error,
        )
        pii_redacted = pii_redacted or response_pii_redacted
        repair_started_at = time.perf_counter()
        (
            repaired_response,
            repair_provider,
            repair_fallback,
        ) = await gateway_router.route_chat_completion(
            repair_request,
            policy=selected_policy,
            chaos_header=chaos_header,
        )
        provider_elapsed_ms += (time.perf_counter() - repair_started_at) * 1000
        if not isinstance(repaired_response, ChatCompletionResponse):
            raise TypeError("JSON repair route returned a stream.")
        repaired_valid, repair_error = _validate_completion(
            repaired_response,
            response_format,
        )
        if not repaired_valid:
            raise HTTPException(
                status_code=502,
                detail={
                    "error": "invalid_json_response",
                    "reason": repair_error or "The repaired response was invalid.",
                },
            )

        total_prompt_tokens += repaired_response.usage.prompt_tokens
        total_completion_tokens += repaired_response.usage.completion_tokens
        total_cost_inr += _estimate_cost(
            repair_provider,
            repaired_response.usage.prompt_tokens,
            repaired_response.usage.completion_tokens,
        )
        completion = repaired_response.model_copy(
            update={
                "usage": ChatCompletionUsage(
                    prompt_tokens=total_prompt_tokens,
                    completion_tokens=total_completion_tokens,
                    total_tokens=total_prompt_tokens + total_completion_tokens,
                )
            }
        )
        provider_used = repair_provider
        fallback_used = fallback_used or repair_fallback

    if cacheable:
        if cache_embedding is None:
            raise RuntimeError("Cacheable request did not produce an embedding.")
        await store_semantic_cache(
            pool,
            team["id"],
            cache_key,
            redacted_prompt,
            cache_embedding,
            completion.model_dump(mode="json"),
            int(team["cache_ttl_seconds"]),
        )
    await record_team_usage(
        pool,
        team["id"],
        total_cost_inr,
        total_prompt_tokens + total_completion_tokens,
    )
    latency_ms = _elapsed_ms(started_at)
    await _push_success_trace(
        team_id=str(team["id"]),
        completion=completion,
        provider=provider_used,
        policy=selected_policy,
        fallback_used=fallback_used,
        prompt_tokens=total_prompt_tokens,
        completion_tokens=total_completion_tokens,
        cost_inr=total_cost_inr,
        pii_redacted=pii_redacted,
        cache_hit=False,
        redacted_prompt=redacted_prompt,
        latency_ms=latency_ms,
        gateway_overhead_ms=_gateway_overhead_ms(started_at, provider_elapsed_ms),
    )
    response.headers["X-Tomato-Cache"] = "MISS" if cacheable else "BYPASS"
    response.headers["X-Tomato-Provider"] = provider_used
    response.headers["X-Tomato-Fallback"] = str(fallback_used).lower()
    return completion


def _cached_completion(cached_response: Any) -> ChatCompletionResponse:
    if isinstance(cached_response, (str, bytes)):
        cached_response = json.loads(cached_response)
    return ChatCompletionResponse.model_validate(cached_response)


def _validate_completion(
    completion: ChatCompletionResponse,
    response_format: dict[str, Any] | None,
) -> tuple[bool, str | None]:
    content = completion.choices[0].message.content if completion.choices else ""
    return validate_json_response(content or "", response_format)


def _make_repair_request(
    request: ChatCompletionRequest,
    invalid_content: str,
    validation_error: str,
    *,
    stream: bool | None = None,
) -> tuple[ChatCompletionRequest, bool]:
    redacted_content, response_pii_redacted = redact_pii(invalid_content)
    updates: dict[str, Any] = {
        "messages": [
            *request.messages,
            ChatCompletionMessage(role="assistant", content=redacted_content),
            ChatCompletionMessage(
                role="user",
                content=(
                    "Repair your previous response and return only valid JSON. "
                    f"Validation error: {validation_error}"
                ),
            ),
        ]
    }
    if stream is not None:
        updates["stream"] = stream
    return request.model_copy(update=updates), response_pii_redacted


def _estimate_cost(provider: str, prompt_tokens: int, completion_tokens: int) -> float:
    if provider == LOCAL_BENCHMARK_PROVIDER_NAME:
        return 0.0
    pricing = PROVIDER_CATALOG[provider]
    return (
        prompt_tokens * pricing["input_cost_inr_per_1m_tokens"]
        + completion_tokens * pricing["output_cost_inr_per_1m_tokens"]
    ) / 1_000_000


def _stream_content(chunks: list[dict[str, Any]]) -> str:
    content_parts: list[str] = []
    for chunk in chunks:
        choices = chunk.get("choices")
        if not isinstance(choices, list):
            continue
        for choice in choices:
            if not isinstance(choice, Mapping):
                continue
            delta = choice.get("delta")
            content = delta.get("content") if isinstance(delta, Mapping) else None
            if isinstance(content, str):
                content_parts.append(content)
    return "".join(content_parts)


def _stream_usage(chunks: list[dict[str, Any]]) -> tuple[int, int]:
    prompt_tokens = 0
    completion_tokens = 0
    for chunk in chunks:
        usage = chunk.get("usage")
        if not isinstance(usage, Mapping):
            continue
        prompt_count = usage.get("prompt_tokens", 0)
        completion_count = usage.get("completion_tokens", 0)
        if isinstance(prompt_count, int) and not isinstance(prompt_count, bool):
            prompt_tokens = prompt_count
        if isinstance(completion_count, int) and not isinstance(completion_count, bool):
            completion_tokens = completion_count
    return prompt_tokens, completion_tokens


async def _iter_chunks(chunks: list[dict[str, Any]]) -> AsyncIterator[dict[str, Any]]:
    for chunk in chunks:
        yield chunk


def _completion_as_stream_chunk(
    completion: ChatCompletionResponse,
) -> dict[str, Any]:
    choices = []
    for choice in completion.choices:
        delta: dict[str, Any] = {"role": "assistant"}
        if choice.message.content is not None:
            delta["content"] = choice.message.content
        if choice.message.tool_calls is not None:
            delta["tool_calls"] = [
                tool_call.model_dump(mode="json")
                for tool_call in choice.message.tool_calls
            ]
        choices.append(
            {
                "index": choice.index,
                "delta": delta,
                "finish_reason": choice.finish_reason,
            }
        )
    return {
        "id": completion.id,
        "object": "chat.completion.chunk",
        "created": completion.created,
        "model": completion.model,
        "choices": choices,
        "usage": completion.usage.model_dump(mode="json"),
    }


def _elapsed_ms(started_at: float) -> int:
    return int((time.perf_counter() - started_at) * 1000)


def _gateway_overhead_ms(started_at: float, provider_elapsed_ms: float) -> int:
    total_elapsed_ms = (time.perf_counter() - started_at) * 1000
    return max(
        0,
        min(
            int(total_elapsed_ms),
            math.ceil(total_elapsed_ms - provider_elapsed_ms),
        ),
    )


async def _push_success_trace(
    *,
    team_id: str,
    completion: ChatCompletionResponse | None,
    provider: str,
    policy: RoutingPolicy,
    fallback_used: bool,
    prompt_tokens: int,
    completion_tokens: int,
    cost_inr: float,
    pii_redacted: bool,
    cache_hit: bool,
    redacted_prompt: str,
    latency_ms: int,
    gateway_overhead_ms: int,
) -> None:
    await push_trace_event(
        "tomato:traces",
        {
            "request_id": completion.id if completion is not None else "stream",
            "team_id": team_id,
            "provider": provider,
            "model": completion.model if completion is not None else "stream",
            "policy": policy,
            "status_code": 200,
            "latency_ms": latency_ms,
            "gateway_overhead_ms": gateway_overhead_ms,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "cost_inr": cost_inr,
            "cache_hit": str(cache_hit).lower(),
            "fallback_used": str(fallback_used).lower(),
            "pii_redacted": str(pii_redacted).lower(),
            "redacted_prompt": redacted_prompt,
        },
    )


async def _format_sse(
    chunks: AsyncIterator[dict[str, Any]],
    after_stream: Callable[[int, int], Awaitable[None]] | None = None,
) -> AsyncIterator[str]:
    prompt_tokens = 0
    completion_tokens = 0
    async for chunk in chunks:
        usage = chunk.get("usage")
        if isinstance(usage, Mapping):
            prompt_count = usage.get("prompt_tokens", 0)
            completion_count = usage.get("completion_tokens", 0)
            if isinstance(prompt_count, int) and not isinstance(prompt_count, bool):
                prompt_tokens = prompt_count
            if isinstance(completion_count, int) and not isinstance(
                completion_count, bool
            ):
                completion_tokens = completion_count
        serialized_chunk = json.dumps(chunk, separators=(",", ":"), ensure_ascii=False)
        yield f"data: {serialized_chunk}\n\n"
    if after_stream is not None:
        await after_stream(prompt_tokens, completion_tokens)
    yield "data: [DONE]\n\n"
