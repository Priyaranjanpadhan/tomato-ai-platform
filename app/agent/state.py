from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, Field, field_validator

from app.schemas import ChatCompletionMessage


class RefundAgentRequest(BaseModel):
    customer_message: str = Field(min_length=1, max_length=10_000)

    @field_validator("customer_message")
    @classmethod
    def validate_customer_message(cls, value: str) -> str:
        message = value.strip()
        if not message:
            raise ValueError("Customer message must not be blank.")
        return message


class RefundAgentResponse(BaseModel):
    resolution: str
    order_id: str | None
    refund_issued: bool


@dataclass(slots=True)
class RefundAgentState:
    customer_message: str
    authorization: str
    messages: list[ChatCompletionMessage] = field(default_factory=list)
    order_id: str | None = None
    order: dict[str, Any] | None = None
    refund_issued: bool = False
