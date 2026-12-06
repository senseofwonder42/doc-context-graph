"""Error descriptions that are safe to log.

LLM exception messages can echo the request (business documents). Only the exception
type and, when available, the HTTP status code are kept.
"""

from __future__ import annotations


def status_code(exc: BaseException) -> int | None:
    """HTTP status code carried by an openai/httpx exception, if any."""
    code = getattr(exc, "status_code", None)
    if code is None:
        response = getattr(exc, "response", None)
        code = getattr(response, "status_code", None)
    return code if isinstance(code, int) else None


def safe_error(exc: BaseException) -> str:
    """`TypeName` or `TypeName(status=504)` — never the exception message."""
    code = status_code(exc)
    name = type(exc).__name__
    return f"{name}(status={code})" if code is not None else name
