import json
from collections.abc import AsyncGenerator
from decimal import Decimal

import httpx
import pytest
from fastapi import FastAPI

from app import main
from app.agent.llm import get_gateway_client
from app.db import get_db_pool
from tests.fakes import FakeOrderPool


def _gateway_response(
    *,
    content: str | None = None,
    tool_call: dict[str, object] | None = None,
) -> dict[str, object]:
    message: dict[str, object] = {"role": "assistant", "content": content}
    if tool_call is not None:
        message["tool_calls"] = [tool_call]
    return {
        "id": "chatcmpl-agent-test",
        "object": "chat.completion",
        "created": 1,
        "model": "fake-model",
        "choices": [
            {
                "index": 0,
                "message": message,
                "finish_reason": "tool_calls" if tool_call else "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "total_tokens": 15,
        },
    }


def _tool_call(call_id: str, name: str, arguments: dict[str, str]) -> dict[str, object]:
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments)},
    }


@pytest.mark.asyncio
async def test_refund_agent_verifies_order_and_issues_refund(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    api_key = "tmt_refund_test_key"
    pool = FakeOrderPool(
        [
            {
                "order_id": "ORD-1002",
                "customer_name": "Priya Patel",
                "restaurant_name": "Olio Wood Fired Pizza",
                "amount_inr": Decimal("799.00"),
                "status": "delayed",
                "issue_notes": "Delivered 65 minutes late, cold food",
                "created_at": None,
            }
        ]
    )
    replies = [
        _gateway_response(
            tool_call=_tool_call(
                "call-lookup",
                "lookup_order",
                {"order_id": "ORD-1002"},
            )
        ),
        _gateway_response(
            tool_call=_tool_call(
                "call-refund",
                "issue_refund",
                {
                    "order_id": "ORD-1002",
                    "reason": "Delivered 65 minutes late and cold",
                },
            )
        ),
        _gateway_response(
            content=(
                "I verified the late delivery and cold food, and issued a "
                "₹799 refund for order ORD-1002."
            )
        ),
    ]
    gateway_requests: list[dict[str, object]] = []

    async def gateway_handler(request: httpx.Request) -> httpx.Response:
        assert str(request.url) == "http://gateway.test/v1/chat/completions"
        assert request.headers["Authorization"] == f"Bearer {api_key}"
        payload = json.loads(request.content)
        gateway_requests.append(payload)
        return httpx.Response(200, json=replies.pop(0))

    transport = httpx.MockTransport(gateway_handler)

    async def provide_gateway_client() -> AsyncGenerator[httpx.AsyncClient, None]:
        async with httpx.AsyncClient(transport=transport) as client:
            yield client

    app: FastAPI = main.app
    app.dependency_overrides[get_db_pool] = lambda: pool
    app.dependency_overrides[get_gateway_client] = provide_gateway_client
    monkeypatch.setattr(main.settings, "GATEWAY_BASE_URL", "http://gateway.test")
    test_transport = httpx.ASGITransport(app=app)

    try:
        async with httpx.AsyncClient(
            transport=test_transport,
            base_url="http://test",
            headers={"Authorization": f"Bearer {api_key}"},
        ) as client:
            response = await client.post(
                "/api/agent/refund",
                json={
                    "customer_message": (
                        "Order ORD-1002 arrived 65 minutes late and cold, "
                        "I want a refund"
                    )
                },
            )
    finally:
        app.dependency_overrides.pop(get_db_pool, None)
        app.dependency_overrides.pop(get_gateway_client, None)

    assert response.status_code == 200
    assert response.json() == {
        "resolution": (
            "I verified the late delivery and cold food, and issued a "
            "₹799 refund for order ORD-1002."
        ),
        "order_id": "ORD-1002",
        "refund_issued": True,
    }
    assert pool.orders["ORD-1002"]["status"] == "refunded"
    assert len(pool.fetch_calls) == 2
    assert len(gateway_requests) == 3
    assert gateway_requests[0]["model"] == "auto"
    assert [tool["function"]["name"] for tool in gateway_requests[0]["tools"]] == [
        "lookup_order",
        "issue_refund",
    ]
    assert gateway_requests[2]["messages"][-1]["role"] == "tool"
    last_tool_result = json.loads(gateway_requests[2]["messages"][-1]["content"])
    assert last_tool_result["refund_issued"] is True
