import json
from typing import Any

import asyncpg

from app.agent.state import RefundAgentState
from app.schemas import ChatCompletionToolCall


async def lookup_order(
    pool: asyncpg.Pool,
    order_id: str,
) -> dict[str, Any] | None:
    order = await pool.fetchrow(
        """
        SELECT order_id, customer_name, restaurant_name, amount_inr,
               status, issue_notes, created_at
        FROM orders
        WHERE order_id = $1
        """,
        order_id,
    )
    return dict(order) if order is not None else None


async def issue_refund(
    pool: asyncpg.Pool,
    order_id: str,
    reason: str,
) -> dict[str, Any] | None:
    order = await pool.fetchrow(
        """
        UPDATE orders
        SET status = 'refunded',
            issue_notes = CASE
                WHEN NULLIF(issue_notes, '') IS NULL
                    THEN 'Refund reason: ' || $2
                ELSE issue_notes || E'\\nRefund reason: ' || $2
            END
        WHERE order_id = $1
          AND status <> 'refunded'
        RETURNING order_id, customer_name, restaurant_name, amount_inr,
                  status, issue_notes, created_at
        """,
        order_id,
        reason,
    )
    return dict(order) if order is not None else None


async def execute_tool_call(
    state: RefundAgentState,
    tool_call: ChatCompletionToolCall,
    pool: asyncpg.Pool,
) -> dict[str, Any]:
    try:
        arguments = json.loads(tool_call.function.arguments)
    except json.JSONDecodeError:
        return {"error": "invalid_tool_arguments"}
    if not isinstance(arguments, dict):
        return {"error": "invalid_tool_arguments"}

    tool_name = tool_call.function.name
    order_id = arguments.get("order_id")
    if not isinstance(order_id, str) or not order_id.strip():
        return {"error": "invalid_order_id"}
    order_id = order_id.strip()

    if tool_name == "lookup_order":
        state.order_id = order_id
        state.order = await lookup_order(pool, order_id)
        if state.order is None:
            return {"error": "order_not_found", "order_id": order_id}
        return {"order": state.order}

    if tool_name == "issue_refund":
        if state.order_id != order_id or state.order is None:
            return {"error": "order_must_be_verified_first"}
        if state.order["status"] == "refunded":
            return {"error": "refund_already_issued"}

        reason = arguments.get("reason")
        if not isinstance(reason, str) or not reason.strip():
            return {"error": "invalid_refund_reason"}
        updated_order = await issue_refund(pool, order_id, reason.strip())
        if updated_order is None:
            state.order = await lookup_order(pool, order_id)
            return {"error": "refund_not_issued"}

        state.order = updated_order
        state.refund_issued = True
        return {"order": updated_order, "refund_issued": True}

    return {"error": "unsupported_tool"}
