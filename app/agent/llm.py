from collections.abc import AsyncGenerator

import httpx
from fastapi import HTTPException
from pydantic import ValidationError

from app.schemas import (
    ChatCompletionMessage,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatCompletionTool,
)


async def get_gateway_client() -> AsyncGenerator[httpx.AsyncClient, None]:
    async with httpx.AsyncClient(timeout=30.0) as client:
        yield client


def _bearer_header(authorization: str) -> str:
    parts = authorization.split()
    if len(parts) != 2 or parts[0].lower() != "bearer":
        raise HTTPException(
            status_code=401,
            detail={"error": "invalid_api_key"},
            headers={"WWW-Authenticate": "Bearer"},
        )
    return f"Bearer {parts[1]}"


async def call_gateway(
    client: httpx.AsyncClient,
    gateway_base_url: str,
    authorization: str,
    messages: list[ChatCompletionMessage],
    tools: list[ChatCompletionTool],
) -> ChatCompletionResponse:
    request = ChatCompletionRequest(
        model="auto",
        messages=messages,
        tools=tools,
        tool_choice="auto",
        temperature=0.2,
        max_tokens=512,
    )
    try:
        response = await client.post(
            f"{gateway_base_url.rstrip('/')}/v1/chat/completions",
            headers={"Authorization": _bearer_header(authorization)},
            json=request.model_dump(mode="json", exclude_none=True),
        )
    except httpx.RequestError as error:
        raise HTTPException(
            status_code=502,
            detail={"error": "gateway_unavailable"},
        ) from error

    if response.is_error:
        try:
            detail = response.json()
        except ValueError:
            detail = {"error": "gateway_request_failed"}
        raise HTTPException(status_code=response.status_code, detail=detail)

    try:
        return ChatCompletionResponse.model_validate(response.json())
    except (ValueError, ValidationError) as error:
        raise HTTPException(
            status_code=502,
            detail={"error": "invalid_gateway_response"},
        ) from error
