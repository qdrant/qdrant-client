from typing import Any, Callable

import httpx

DEFAULT_PORTS = {"http": 80, "https": 443}


def _port(url: httpx.URL) -> int | None:
    return url.port if url.port is not None else DEFAULT_PORTS.get(url.scheme)


def keeps_api_key(base_url: httpx.URL, url: httpx.URL) -> bool:
    """Whether a request to `url` may carry the api key given for `base_url`

    The same rule httpx applies to the Authorization header on redirects: the same origin, or an
    upgrade from http to https on the same host.
    """
    if url.host != base_url.host:
        return False
    if url.scheme == base_url.scheme:
        return _port(url) == _port(base_url)
    return (
        base_url.scheme == "http"
        and _port(base_url) == 80
        and url.scheme == "https"
        and _port(url) == 443
    )


def _add_request_hook(
    client_kwargs: dict[str, Any], hook: Callable[[httpx.Request], Any]
) -> dict[str, Any]:
    event_hooks = client_kwargs.get("event_hooks") or {}
    request_hooks = [*event_hooks.get("request", []), hook]
    return {**client_kwargs, "event_hooks": {**event_hooks, "request": request_hooks}}


def with_api_key_guard(client_kwargs: dict[str, Any], base_url: str) -> dict[str, Any]:
    """Add a hook which keeps the api-key header from following a redirect to another host

    httpx only drops the Authorization header there, and calls request hooks for every redirect.
    """
    base = httpx.URL(base_url)

    def drop_api_key(request: httpx.Request) -> None:
        if not keeps_api_key(base, request.url):
            request.headers.pop("api-key", None)

    return _add_request_hook(client_kwargs, drop_api_key)


def async_with_api_key_guard(client_kwargs: dict[str, Any], base_url: str) -> dict[str, Any]:
    base = httpx.URL(base_url)

    async def drop_api_key(request: httpx.Request) -> None:
        if not keeps_api_key(base, request.url):
            request.headers.pop("api-key", None)

    return _add_request_hook(client_kwargs, drop_api_key)
