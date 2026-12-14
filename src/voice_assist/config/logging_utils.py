import json
import logging
import traceback
from typing import Any


def _safe_json(value: Any) -> str:
    try:
        return json.dumps(value, ensure_ascii=False, indent=2, default=str)
    except (TypeError, ValueError):
        return repr(value)


def format_exception_full(exc: BaseException, *, context: str = "") -> str:
    """Single string with type, message, API payload (if any), and traceback."""
    from openai import APIStatusError

    lines: list[str] = []
    if context:
        lines.append(context)
    lines.append(f"exception_type: {type(exc).__name__}")
    lines.append(f"exception_message: {exc!s}")

    if isinstance(exc, APIStatusError):
        lines.append(f"http_status: {exc.status_code}")
        body = getattr(exc, "body", None)
        if body is not None:
            lines.append(f"response_body:\n{_safe_json(body)}")
        response = getattr(exc, "response", None)
        if response is not None:
            try:
                text = response.text
                if text:
                    lines.append(f"response_text:\n{text}")
            except Exception as read_err:
                lines.append(f"response_text: <unreadable: {read_err}>")
        request_id = getattr(exc, "request_id", None)
        if request_id:
            lines.append(f"request_id: {request_id}")

    cause = exc.__cause__
    if cause is not None:
        lines.append(f"caused_by: {type(cause).__name__}: {cause}")

    lines.append("traceback:")
    lines.extend(traceback.format_exception(type(exc), exc, exc.__traceback__))
    return "\n".join(lines)


def log_error_full(logger: logging.Logger, context: str, exc: BaseException) -> None:
    """Write complete error to logs (errors.log via ERROR level)."""
    logger.error("%s", format_exception_full(exc, context=context))