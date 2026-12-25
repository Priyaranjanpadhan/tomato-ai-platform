import json

import asyncpg
import httpx
from fastapi import HTTPException

from app.agent.llm import call_gateway
from app.agent.nodes import execute_tool_call
from app.agent.prompts import REFUND_TOOLS, SYSTEM_PROMPT
from app.agent.state import RefundAgentResponse, RefundAgentState
from app.schemas import ChatCompletionMessage

MAX_TOOL_ROUNDS = 5


async def run_refund_agent(
    customer_message: str,
    authorization: str,
    pool: asyncpg.Pool,
    gateway_client: httpx.AsyncClient,
    gateway_base_url: str,
) -> RefundAgentResponse:
    state = RefundAgentState(
        customer_message=customer_message,
        authorization=authorization,
        messages=[
            ChatCompletionMessage(role="system", content=SYSTEM_PROMPT),
            ChatCompletionMessage(role="user", content=customer_message),
        ],
    )

    for _ in range(MAX_TOOL_ROUNDS):
        response = await call_gateway(
            gateway_client,
            gateway_base_url,
            state.authorization,
            state.messages,
            REFUND_TOOLS,
        )
        if not response.choices:
            raise HTTPException(
                status_code=502,
                detail={"error": "empty_gateway_response"},
            )

        assistant_message = response.choices[0].message
        state.messages.append(
            ChatCompletionMessage(
                role="assistant",
                content=assistant_message.content,
                tool_calls=assistant_message.tool_calls,
            )
        )
        if not assistant_message.tool_calls:
            resolution = assistant_message.content
            if resolution is None or not resolution.strip():
                raise HTTPException(
                    status_code=502,
                    detail={"error": "empty_agent_resolution"},
                )
            return RefundAgentResponse(
                resolution=resolution.strip(),
                order_id=state.order_id,
                refund_issued=state.refund_issued,
            )

        for tool_call in assistant_message.tool_calls:
            result = await execute_tool_call(state, tool_call, pool)
            state.messages.append(
                ChatCompletionMessage(
                    role="tool",
                    name=tool_call.function.name,
                    tool_call_id=tool_call.id,
                    content=json.dumps(result, ensure_ascii=False, default=str),
                )
            )

    raise HTTPException(
        status_code=502,
        detail={"error": "agent_tool_round_limit"},
    )
