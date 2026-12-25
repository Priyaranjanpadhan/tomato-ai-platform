import json
import re
from collections.abc import Mapping, Sequence
from typing import Any

from fastapi import HTTPException

from app.schemas import ChatCompletionMessage

_AADHAAR_PATTERN = re.compile(
    r"(?<![A-Z0-9])\d{4}(?:[ -]?\d{4}){2}(?![A-Z0-9])",
    re.IGNORECASE,
)
_PHONE_PATTERN = re.compile(
    r"(?<![A-Z0-9])(?:\+91[\s-]?)?[6-9]\d{9}(?![A-Z0-9])",
    re.IGNORECASE,
)
_EMAIL_PATTERN = re.compile(
    r"(?<![\w.+-])[\w.!#$%&'*+/=?^`{|}~-]+@[\w.-]+\.[A-Z]{2,}(?![\w-])",
    re.IGNORECASE,
)
_PAN_PATTERN = re.compile(
    r"(?<![A-Z0-9])[A-Z]{5}\d{4}[A-Z](?![A-Z0-9])",
    re.IGNORECASE,
)


def redact_pii(text: str) -> tuple[str, bool]:
    redacted = False
    replacements = (
        (_AADHAAR_PATTERN, "[REDACTED_AADHAAR]"),
        (_EMAIL_PATTERN, "[REDACTED_EMAIL]"),
        (_PHONE_PATTERN, "[REDACTED_PHONE]"),
        (_PAN_PATTERN, "[REDACTED_PAN]"),
    )
    for pattern, replacement in replacements:
        text, count = pattern.subn(replacement, text)
        redacted = redacted or count > 0
    return text, redacted


def _message_data(
    message: ChatCompletionMessage | Mapping[str, Any],
) -> dict[str, Any]:
    if isinstance(message, ChatCompletionMessage):
        return message.model_dump()
    if isinstance(message, Mapping):
        return dict(message)
    raise TypeError("Each message must be a ChatCompletionMessage or mapping.")


def _redact_content(content: Any) -> tuple[Any, bool]:
    if isinstance(content, str):
        return redact_pii(content)
    if isinstance(content, list):
        redacted_items: list[Any] = []
        any_redacted = False
        for item in content:
            redacted_item, item_was_redacted = _redact_content(item)
            redacted_items.append(redacted_item)
            any_redacted = any_redacted or item_was_redacted
        return redacted_items, any_redacted
    if isinstance(content, Mapping):
        redacted_mapping: dict[Any, Any] = {}
        any_redacted = False
        for key, value in content.items():
            redacted_value, value_was_redacted = _redact_content(value)
            redacted_mapping[key] = redacted_value
            any_redacted = any_redacted or value_was_redacted
        return redacted_mapping, any_redacted
    return content, False


def redact_messages(
    messages: Sequence[ChatCompletionMessage | Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], bool]:
    redacted_messages: list[dict[str, Any]] = []
    any_redacted = False

    for message in messages:
        message_data = _message_data(message)
        for field in ("content", "tool_calls"):
            if field in message_data:
                value, value_was_redacted = _redact_content(message_data[field])
                message_data[field] = value
                any_redacted = any_redacted or value_was_redacted
        redacted_messages.append(message_data)

    return redacted_messages, any_redacted


def _content_strings(value: Any) -> Sequence[str]:
    if isinstance(value, str):
        return (value,)
    if isinstance(value, Mapping):
        return tuple(
            text
            for nested_value in value.values()
            for text in _content_strings(nested_value)
        )
    if isinstance(value, (list, tuple)):
        return tuple(
            text for nested_value in value for text in _content_strings(nested_value)
        )
    return ()


def check_blocked_topics(
    messages: Sequence[ChatCompletionMessage | Mapping[str, Any]],
    blocked_topics: list[str],
) -> None:
    topics = [
        (topic, topic.strip().casefold()) for topic in blocked_topics if topic.strip()
    ]
    for message in messages:
        content = _message_data(message).get("content")
        text = " ".join(_content_strings(content)).casefold()
        for original_topic, normalized_topic in topics:
            if normalized_topic in text:
                raise HTTPException(
                    status_code=400,
                    detail={
                        "error": "blocked_topic",
                        "topic": original_topic,
                    },
                )


def _json_schema(response_format: Mapping[str, Any]) -> Mapping[str, Any] | None:
    schema_container = response_format.get("json_schema")
    if not isinstance(schema_container, Mapping):
        schema_container = response_format.get("schema")
    if not isinstance(schema_container, Mapping):
        return None

    nested_schema = schema_container.get("schema")
    if isinstance(nested_schema, Mapping):
        return nested_schema
    return schema_container


def validate_json_response(
    content: str,
    response_format: dict[str, Any] | None,
) -> tuple[bool, str | None]:
    if response_format is None:
        return True, None

    format_type = response_format.get("type")
    if format_type not in {"json_object", "json_schema"}:
        return True, None

    try:
        parsed = json.loads(content)
    except json.JSONDecodeError as error:
        return (
            False,
            f"Invalid JSON at line {error.lineno}, column {error.colno}: {error.msg}",
        )

    if format_type == "json_object" and not isinstance(parsed, dict):
        return False, "Expected a JSON object."

    schema = _json_schema(response_format) if format_type == "json_schema" else None
    if schema is None:
        return True, None

    required = schema.get("required", [])
    if not isinstance(required, list) or not all(
        isinstance(key, str) for key in required
    ):
        return False, "JSON schema 'required' must be a list of strings."

    if required and not isinstance(parsed, dict):
        return False, "Expected a JSON object with the required schema keys."

    missing = [key for key in required if key not in parsed]
    if missing:
        return False, f"Missing required JSON schema keys: {', '.join(missing)}"

    return True, None
