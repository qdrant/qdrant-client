import asyncio
from concurrent.futures import Future
import importlib.metadata
import inspect
import logging
from threading import Thread
from typing import Any
from collections import namedtuple

import httpx

from qdrant_client.auth import BearerAuth
from qdrant_client.common.client_warnings import show_warning

Version = namedtuple("Version", ["major", "minor", "rest"])

# options of the REST client that decide whether the server can be reached at all
CHECK_CLIENT_OPTIONS = ("verify", "cert", "proxy", "proxies", "trust_env", "http1", "http2")


def start_compatibility_check(
    rest_uri: str,
    rest_headers: dict[str, Any],
    auth: Any,
    timeout: int,
    client_options: dict[str, Any],
    loop: asyncio.AbstractEventLoop | None = None,
) -> None:
    Thread(
        target=check_compatibility,
        args=(rest_uri, rest_headers, auth, timeout, client_options, loop),
        daemon=True,
    ).start()


def async_start_compatibility_check(
    rest_uri: str,
    rest_headers: dict[str, Any],
    auth: Any,
    timeout: int,
    client_options: dict[str, Any],
) -> None:
    # The async client generator calls this instead of start_compatibility_check, so a token from an
    # async auth_token_provider can be awaited on the event loop the client is created in
    try:
        loop: asyncio.AbstractEventLoop | None = asyncio.get_running_loop()
    except RuntimeError:  # no running loop: the check is sent without the token
        loop = None
    start_compatibility_check(rest_uri, rest_headers, auth, timeout, client_options, loop)


def check_compatibility(
    rest_uri: str,
    rest_headers: dict[str, Any],
    auth: Any,
    timeout: int,
    client_options: dict[str, Any],
    loop: asyncio.AbstractEventLoop | None = None,
) -> None:
    try:
        client_version = importlib.metadata.version("qdrant-client")
        server_version = get_server_version(
            rest_uri, rest_headers, _get_check_auth(auth, loop, timeout), timeout, **client_options
        )

        if not server_version:
            show_warning(
                message="Failed to obtain server version. Unable to check client-server compatibility."
                " Set check_compatibility=False to skip version check.",
                category=UserWarning,
                stacklevel=2,
            )
        elif not is_compatible(client_version, server_version):
            show_warning(
                message=f"Qdrant client version {client_version} is incompatible with server "
                f"version {server_version}. Major versions should match and minor version difference "
                "must not exceed 1. Set check_compatibility=False to skip version check.",
                category=UserWarning,
                stacklevel=2,
            )
    except Exception:
        show_warning(
            message="Failed to obtain server version. Unable to check client-server compatibility."
            " Set check_compatibility=False to skip version check.",
            category=UserWarning,
            stacklevel=2,
        )


def _get_check_auth(auth: Any, loop: asyncio.AbstractEventLoop | None, timeout: int) -> Any:
    # The check is sent synchronously from its own thread. A sync auth_token_provider is called here,
    # an async one is awaited on the client's event loop. Without a token the check is sent as is:
    # Qdrant doesn't require auth on its root endpoint, only a proxy in front of it might
    if not isinstance(auth, BearerAuth):
        return auth
    token: Any = auth.auth_token_provider()
    if inspect.isawaitable(token):
        token = _await_on_loop(token, loop, timeout)
        if token is None:
            return None
    return BearerAuth(lambda: token)


def _await_on_loop(token: Any, loop: asyncio.AbstractEventLoop | None, timeout: int) -> str | None:
    if loop is not None and inspect.iscoroutine(token):
        result: Future[str | None] = Future()

        def start() -> None:  # runs on the loop
            task = loop.create_task(token)
            # like asyncio's own tasks made for a caller: if the loop is closed before this one
            # finishes, that's not worth a "Task was destroyed but it is pending!" log
            task._log_destroy_pending = False  # type: ignore[attr-defined]
            task.add_done_callback(
                lambda t: result.set_result(None if t.cancelled() or t.exception() else t.result())
            )

        try:
            loop.call_soon_threadsafe(start)
            return result.result(timeout)
        except Exception:  # the loop is closed, or no token in time
            pass
    if (
        (loop is None or loop.is_closed())
        and inspect.iscoroutine(token)
        and inspect.getcoroutinestate(token) == inspect.CORO_CREATED
    ):
        token.close()  # nothing will run it any more, close it to avoid a RuntimeWarning
    return None


def get_server_version(
    rest_uri: str,
    rest_headers: dict[str, Any],
    auth_provider: BearerAuth | None,
    timeout: int,
    **client_options: Any,
) -> str | None:
    with httpx.Client(**client_options) as client:
        response = client.get(rest_uri, headers=rest_headers, auth=auth_provider, timeout=timeout)

    if response.status_code == 200:
        version_info = response.json().get("version", None)
        if not version_info:
            logging.debug(
                f"Unable to parse response from server: {response}, server version defaults to None"
            )
        return version_info
    else:
        logging.debug(
            f"Unexpected response from server: {response}, server version defaults to None"
        )
    return None


def parse_version(version: str) -> Version:
    if not version:
        raise ValueError("Version is None")
    try:
        major, minor, *rest = version.split(".")
        return Version(int(major), int(minor), rest)
    except ValueError as er:
        raise ValueError(
            f"Unable to parse version, expected format: x.y.z, found: {version}"
        ) from er


def is_compatible(client_version: str | None, server_version: str | None) -> bool:
    if not client_version:
        logging.debug(f"Unable to compare with client version {client_version}")
        return False

    if not server_version:
        logging.debug(f"Unable to compare with server version {server_version}")
        return False

    if client_version == server_version:
        return True

    try:
        parsed_server_version = parse_version(server_version)
        parsed_client_version = parse_version(client_version)
    except ValueError as er:
        logging.debug(f"Unable to compare versions: {er}")
        return False

    major_dif = abs(parsed_server_version.major - parsed_client_version.major)
    if major_dif >= 1:
        return False
    return abs(parsed_server_version.minor - parsed_client_version.minor) <= 1
