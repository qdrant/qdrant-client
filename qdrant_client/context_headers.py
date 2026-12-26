from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar
from typing import AsyncIterator, Awaitable, Callable, Iterator

from httpx import Request, Response

from qdrant_client.common.client_warnings import show_warning_once

_context_headers: ContextVar[dict[str, str]] = ContextVar("_context_headers", default={})


def get_context_headers() -> dict[str, str]:
    return _context_headers.get()


def _drop_user_agent(extra_headers: dict[str, str]) -> dict[str, str]:
    # the client always sends its own User-Agent, as it does for `headers` passed to the client
    if not any(key.lower() == "user-agent" for key in extra_headers):
        return extra_headers
    show_warning_once(
        message="`User-Agent` has been passed in `headers`, but "
        "it will be overridden with the builtin value.",
        category=UserWarning,
        stacklevel=6,
    )
    return {key: value for key, value in extra_headers.items() if key.lower() != "user-agent"}


def _merge_headers(current: dict[str, str], extra_headers: dict[str, str]) -> dict[str, str]:
    merged: dict[str, str] = {}
    by_lower: dict[str, str] = {}
    for source in (current, extra_headers):
        for key, value in source.items():
            lower_key = key.lower()
            if lower_key in by_lower:
                del merged[by_lower[lower_key]]
            by_lower[lower_key] = key
            merged[key] = value
    return merged


@contextmanager
def headers(extra_headers: dict[str, str]) -> Iterator[None]:
    current = _context_headers.get()
    merged = _merge_headers(current, _drop_user_agent(extra_headers))
    token = _context_headers.set(merged)
    try:
        yield
    finally:
        _context_headers.reset(token)


@asynccontextmanager
async def async_headers(extra_headers: dict[str, str]) -> AsyncIterator[None]:
    current = _context_headers.get()
    merged = _merge_headers(current, _drop_user_agent(extra_headers))
    token = _context_headers.set(merged)
    try:
        yield
    finally:
        _context_headers.reset(token)


def rest_headers_middleware(
    request: Request, call_next: Callable[[Request], Response]
) -> Response:
    for key, value in get_context_headers().items():
        request.headers[key] = value
    return call_next(request)


async def async_rest_headers_middleware(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    for key, value in get_context_headers().items():
        request.headers[key] = value
    return await call_next(request)
