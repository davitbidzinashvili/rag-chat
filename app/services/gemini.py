"""Shared helpers for talking to the Google Gemini API.

One client is shared by the embedder and the LLM. Free-tier keys are rate
limited (HTTP 429) and the service sometimes answers "high demand" (HTTP 503),
so every call goes through `with_retry`, which waits and tries again a few
times before giving up.
"""

import time
from collections.abc import Callable
from functools import lru_cache
from typing import TypeVar

from app.config import settings

T = TypeVar("T")

RETRYABLE_STATUS = {429, 500, 503, 504}


class GeminiNotConfigured(RuntimeError):
    """Raised when GEMINI_API_KEY is not set."""


class GeminiError(RuntimeError):
    """Raised when a Gemini API call fails (network, quota, invalid key, ...)."""


def api_error_types() -> tuple:
    """google.genai.errors.APIError, or an empty tuple if the SDK is missing."""
    try:
        from google.genai import errors

        return (errors.APIError,)
    except ImportError:
        return ()


def is_retryable(exc: Exception) -> bool:
    return getattr(exc, "code", None) in RETRYABLE_STATUS


def with_retry(
    call: Callable[[], T],
    attempts: int = 4,
    base_delay: float = 2.0,
    sleep: Callable[[float], None] = time.sleep,
) -> T:
    """Run `call`; on a temporary API error wait 2s, 4s, 8s ... and retry.

    Any API error is re-raised as GeminiError, so callers deal with one type.
    """
    error_types = api_error_types()
    for attempt in range(attempts):
        try:
            return call()
        except error_types as exc:
            if attempt == attempts - 1 or not is_retryable(exc):
                raise GeminiError(describe(exc)) from exc
            sleep(base_delay * 2**attempt)
    raise AssertionError("unreachable")


def describe(exc: Exception) -> str:
    """Short, human-readable error text (no stack traces, no request dumps)."""
    code = getattr(exc, "code", None)
    if code == 429:
        return "Gemini free-tier rate limit reached. Wait a minute and try again."
    if code in (401, 403):
        return "Gemini rejected the API key. Check GEMINI_API_KEY in .env."
    if code == 404:
        return (
            "Gemini model not found. Check LLM_MODEL and EMBEDDING_MODEL in .env "
            "(see .env.example for working values)."
        )
    message = getattr(exc, "message", None) or str(exc)
    return f"Gemini API error ({code}): {message}" if code else message


def make_client(api_key: str):
    if not api_key:
        raise GeminiNotConfigured(
            "GEMINI_API_KEY is not set. Get a free key at "
            "https://aistudio.google.com/apikey and put it in the .env file."
        )
    from google import genai  # lazy: only needed when we really call the API

    return genai.Client(api_key=api_key)


@lru_cache(maxsize=1)
def get_client():
    """Shared client for the whole app (created on first real use)."""
    return make_client(settings.gemini_api_key)
