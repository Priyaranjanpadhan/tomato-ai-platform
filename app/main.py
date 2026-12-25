import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import FastAPI, Header, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse

from app.config import settings
from app.db import close_db_pool, get_db_pool, init_db_pool
from app.gateway.providers import (
    BaseProvider,
    GeminiProvider,
    GroqProvider,
    ProviderError,
)
from app.gateway.router import GatewayRouter, RoutingPolicy
from app.redis_client import close_redis, get_redis
from app.schemas import ChatCompletionRequest, ChatCompletionResponse


def _build_gateway_router() -> GatewayRouter:
    providers: dict[str, BaseProvider] = {}
    if settings.GEMINI_API_KEY and settings.GEMINI_API_KEY.get_secret_value().strip():
        providers["gemini"] = GeminiProvider()
    if settings.GROQ_API_KEY and settings.GROQ_API_KEY.get_secret_value().strip():
        providers["groq"] = GroqProvider()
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


@app.post("/v1/chat/completions", response_model=ChatCompletionResponse)
async def chat_completions(
    chat_request: ChatCompletionRequest,
    response: Response,
    http_request: Request,
    chaos_header: Annotated[str | None, Header(alias="X-Tomato-Chaos")] = None,
    policy: Annotated[RoutingPolicy, Header(alias="X-Tomato-Policy")] = "auto",
) -> ChatCompletionResponse | StreamingResponse:
    gateway_router: GatewayRouter = http_request.app.state.gateway_router
    if chat_request.stream:
        chunks, provider_used, fallback_used = await gateway_router.stream(
            chat_request,
            policy=policy,
            chaos_header=chaos_header,
        )
        headers = {
            "X-Tomato-Provider": provider_used,
            "X-Tomato-Fallback": str(fallback_used).lower(),
        }
        return StreamingResponse(
            _format_sse(chunks),
            media_type="text/event-stream",
            headers=headers,
        )

    completion, provider_used, fallback_used = await gateway_router.complete(
        chat_request,
        policy=policy,
        chaos_header=chaos_header,
    )
    response.headers["X-Tomato-Provider"] = provider_used
    response.headers["X-Tomato-Fallback"] = str(fallback_used).lower()
    return completion


async def _format_sse(
    chunks: AsyncIterator[dict[str, Any]],
) -> AsyncIterator[str]:
    async for chunk in chunks:
        serialized_chunk = json.dumps(
            chunk, separators=(",", ":"), ensure_ascii=False
        )
        yield f"data: {serialized_chunk}\n\n"
    yield "data: [DONE]\n\n"
