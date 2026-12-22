import inspect
import logging
from typing import Any
from collections import namedtuple

import httpx2

from qdrant_client.auth import BearerAuth
from qdrant_client.common.tls import with_ssl_context

Version = namedtuple("Version", ["major", "minor", "rest"])

# options of the REST client that decide whether the server can be reached at all
CHECK_CLIENT_OPTIONS = ("verify", "cert", "proxy", "proxies", "trust_env", "http1", "http2")


def _get_sync_auth(auth_provider: BearerAuth | None) -> BearerAuth | None:
    # The check is sent synchronously from a thread, so a token from an async auth_token_provider
    # can't be awaited. Qdrant doesn't require auth on its root endpoint: send the check without it
    if not isinstance(auth_provider, BearerAuth):
        return auth_provider
    token: Any = auth_provider.auth_token_provider()
    if inspect.isawaitable(token):
        if inspect.iscoroutine(token):
            token.close()  # never awaited, close it to avoid a RuntimeWarning
        return None
    return BearerAuth(lambda: token)


def get_server_version(
    rest_uri: str,
    rest_headers: dict[str, Any],
    auth_provider: BearerAuth | None,
    timeout: int,
    **client_options: Any,
) -> str | None:
    with httpx2.Client(**with_ssl_context(client_options)) as client:
        response = client.get(
            rest_uri, headers=rest_headers, auth=_get_sync_auth(auth_provider), timeout=timeout
        )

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
