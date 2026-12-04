"""Content-free measurement of logical model requests."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from urllib.parse import urlsplit

logger = logging.getLogger(__name__)
_purpose = ContextVar("chat_request_purpose", default="chat")


@contextmanager
def chat_request_purpose(purpose: str):
    token = _purpose.set(purpose)
    try:
        yield
    finally:
        _purpose.reset(token)


def current_chat_purpose() -> str:
    return _purpose.get()


def _read(data, name):
    if isinstance(data, Mapping):
        return data.get(name)
    return getattr(data, name, None)


def _number(data, name) -> int | None:
    value = _read(data, name)
    return value if type(value) is int and value >= 0 else None


def _usage(response) -> dict[str, int | None]:
    usage = _read(response, "usage")
    prompt = _number(usage, "prompt_tokens")
    cached = _number(_read(usage, "prompt_tokens_details"), "cached_tokens")
    if cached is None:
        cached = _number(usage, "prompt_cache_hit_tokens")
    uncached = _number(usage, "prompt_cache_miss_tokens")
    if uncached is None and prompt is not None and cached is not None and cached <= prompt:
        uncached = prompt - cached
    return {
        "input_tokens": prompt,
        "output_tokens": _number(usage, "completion_tokens"),
        "total_tokens": _number(usage, "total_tokens"),
        "cached_input_tokens": cached,
        "uncached_input_tokens": uncached,
        "reasoning_tokens": _number(_read(usage, "completion_tokens_details"), "reasoning_tokens"),
    }


def _log_request(purpose, base_url, model, item_count, started, result, error):
    try:
        provider = urlsplit(base_url or "").hostname
    except ValueError:
        provider = None
    choices = _read(result, "choices")
    finish = _read(choices[0], "finish_reason") if isinstance(choices, (list, tuple)) and choices else None
    event = {
        "task": purpose, "provider": provider,
        "model": model, "elapsed_ms": round((time.perf_counter() - started) * 1000, 1),
        "status": "ok" if error is None else "error", "error_class": error,
        "finish_reason": finish if finish in ("stop", "length", "content_filter", "tool_calls", "function_call") else None,
        "items": item_count,
        **_usage(result),
    }
    logger.info("model_usage %s", json.dumps(event, ensure_ascii=False, separators=(",", ":")))


async def measured_request(
    purpose: str, request, base_url: str | None, *, usage_item_count: int | None = None, **kwargs,
):
    """Track one SDK request, including internal retry time (not individual retry usage)."""
    started = time.perf_counter()
    result = None
    error = None
    try:
        result = await request(**kwargs)
        return result
    except (Exception, asyncio.CancelledError) as exc:
        error = type(exc).__name__
        raise
    finally:
        if logger.isEnabledFor(logging.INFO):
            try:
                _log_request(purpose, base_url, kwargs.get("model"), usage_item_count, started, result, error)
            except Exception:
                # Telemetry must not override a successful response or mask the
                # original request error, even with an incompatible SDK response.
                pass
