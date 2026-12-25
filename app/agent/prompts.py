from app.schemas import ChatCompletionTool

SYSTEM_PROMPT = """
You resolve customer requests about restaurant orders and refunds.
Use lookup_order to verify an order before making a decision. Base your decision
on the order record, and call issue_refund only when the verified order supports
the customer's refund request. Never say a refund was issued unless the tool
confirms it. If the order is missing or the request is not supported by its
record, explain that clearly and do not issue a refund.
""".strip()

REFUND_TOOLS = [
    ChatCompletionTool(
        function={
            "name": "lookup_order",
            "description": "Look up an order using its order ID.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {
                        "type": "string",
                        "description": "The order ID, for example ORD-1002.",
                    }
                },
                "required": ["order_id"],
                "additionalProperties": False,
            },
        }
    ),
    ChatCompletionTool(
        function={
            "name": "issue_refund",
            "description": "Issue a refund for a verified order.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {
                        "type": "string",
                        "description": "The verified order ID.",
                    },
                    "reason": {
                        "type": "string",
                        "description": "The verified reason for the refund.",
                    },
                },
                "required": ["order_id", "reason"],
                "additionalProperties": False,
            },
        }
    ),
]
