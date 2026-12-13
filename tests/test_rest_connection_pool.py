import asyncio
from typing import Any

import httpx
import pytest
from httpcore._backends.mock import AsyncMockBackend, MockBackend

from qdrant_client import AsyncQdrantClient, QdrantClient
from qdrant_client.async_qdrant_remote import AsyncQdrantRemote
from qdrant_client.qdrant_remote import QdrantRemote

_EMPTY_COLLECTIONS_BODY = b'{"result":{"collections":[]},"status":"ok","time":0.0}'
_OK_HTTP11_RESPONSE = (
    b"HTTP/1.1 200 OK\r\n"
    b"Content-Type: application/json\r\n"
    + f"Content-Length: {len(_EMPTY_COLLECTIONS_BODY)}\r\n\r\n".encode()
    + _EMPTY_COLLECTIONS_BODY
)


class _CountingMockBackend(MockBackend):
    def __init__(self, buffer: list[bytes]) -> None:
        super().__init__(buffer)
        self.connect_count = 0

    def connect_tcp(self, *args: Any, **kwargs: Any) -> Any:
        self.connect_count += 1
        return super().connect_tcp(*args, **kwargs)


class _AsyncCountingMockBackend(AsyncMockBackend):
    def __init__(self, buffer: list[bytes]) -> None:
        super().__init__(buffer)
        self.connect_count = 0

    async def connect_tcp(self, *args: Any, **kwargs: Any) -> Any:
        self.connect_count += 1
        return await super().connect_tcp(*args, **kwargs)


@pytest.mark.parametrize(
    "init_kwargs",
    [
        {},
        {"host": "localhost"},
        {"host": "127.0.0.1"},
        {"url": "http://localhost:6333"},
        {"url": "http://127.0.0.1:6333"},
        {"url": "http://example.com:6333"},
    ],
)
def test_sync_client_default_keepalive_enabled(init_kwargs: dict[str, Any]) -> None:
    client = QdrantClient(**init_kwargs, check_compatibility=False, trust_env=False)
    try:
        assert isinstance(client._client, QdrantRemote)
        assert "limits" not in client._client._rest_args
        pool = client._client.openapi_client.client._client._transport._pool
        assert pool._max_connections == httpx._config.DEFAULT_LIMITS.max_connections
        assert pool._max_keepalive_connections == (
            httpx._config.DEFAULT_LIMITS.max_keepalive_connections
        )
        assert pool._max_keepalive_connections > 0
    finally:
        client.close()


@pytest.mark.parametrize(
    "init_kwargs",
    [
        {},
        {"host": "localhost"},
        {"host": "127.0.0.1"},
        {"url": "http://localhost:6333"},
        {"url": "http://127.0.0.1:6333"},
        {"url": "http://example.com:6333"},
    ],
)
def test_async_client_default_keepalive_enabled(init_kwargs: dict[str, Any]) -> None:
    async def _run() -> None:
        client = AsyncQdrantClient(**init_kwargs, check_compatibility=False, trust_env=False)
        try:
            assert isinstance(client._client, AsyncQdrantRemote)
            assert "limits" not in client._client._rest_args
            pool = client._client.openapi_client.client._async_client._transport._pool
            assert pool._max_connections == httpx._config.DEFAULT_LIMITS.max_connections
            assert pool._max_keepalive_connections == (
                httpx._config.DEFAULT_LIMITS.max_keepalive_connections
            )
            assert pool._max_keepalive_connections > 0
        finally:
            await client.close()

    asyncio.run(_run())


@pytest.mark.parametrize("host", ["localhost", "127.0.0.1", "example.com"])
def test_pool_size_respected_for_localhost_and_remote(host: str) -> None:
    sync_client = QdrantClient(host=host, pool_size=7, check_compatibility=False, trust_env=False)
    try:
        assert isinstance(sync_client._client, QdrantRemote)
        assert sync_client._client._rest_args["limits"] == httpx.Limits(max_connections=7)
        sync_pool = sync_client._client.openapi_client.client._client._transport._pool
        assert sync_pool._max_connections == 7
        assert sync_pool._max_keepalive_connections == 7
    finally:
        sync_client.close()

    async def _run_async() -> None:
        async_client = AsyncQdrantClient(
            host=host, pool_size=7, check_compatibility=False, trust_env=False
        )
        try:
            assert isinstance(async_client._client, AsyncQdrantRemote)
            assert async_client._client._rest_args["limits"] == httpx.Limits(max_connections=7)
            async_pool = async_client._client.openapi_client.client._async_client._transport._pool
            assert async_pool._max_connections == 7
            assert async_pool._max_keepalive_connections == 7
        finally:
            await async_client.close()

    asyncio.run(_run_async())


@pytest.mark.parametrize("host", ["localhost", "127.0.0.1"])
def test_custom_limits_override_respected(host: str) -> None:
    custom_limits = httpx.Limits(
        max_connections=12, max_keepalive_connections=0, keepalive_expiry=2.0
    )

    sync_client = QdrantClient(
        host=host, limits=custom_limits, check_compatibility=False, trust_env=False
    )
    try:
        assert isinstance(sync_client._client, QdrantRemote)
        assert sync_client._client._rest_args["limits"] == custom_limits
        sync_pool = sync_client._client.openapi_client.client._client._transport._pool
        assert sync_pool._max_connections == 12
        assert sync_pool._max_keepalive_connections == 0
        assert sync_pool._keepalive_expiry == 2.0
    finally:
        sync_client.close()

    async def _run_async() -> None:
        async_client = AsyncQdrantClient(
            host=host, limits=custom_limits, check_compatibility=False, trust_env=False
        )
        try:
            assert isinstance(async_client._client, AsyncQdrantRemote)
            assert async_client._client._rest_args["limits"] == custom_limits
            async_pool = async_client._client.openapi_client.client._async_client._transport._pool
            assert async_pool._max_connections == 12
            assert async_pool._max_keepalive_connections == 0
            assert async_pool._keepalive_expiry == 2.0
        finally:
            await async_client.close()

    asyncio.run(_run_async())


def test_pool_size_and_limits_mutually_exclusive() -> None:
    custom_limits = httpx.Limits(max_connections=10)

    with pytest.raises(ValueError, match="mutually exclusive"):
        QdrantClient(
            host="localhost",
            pool_size=5,
            limits=custom_limits,
            check_compatibility=False,
        )

    with pytest.raises(ValueError, match="mutually exclusive"):
        AsyncQdrantClient(
            host="localhost",
            pool_size=5,
            limits=custom_limits,
            check_compatibility=False,
        )


@pytest.mark.parametrize("url", ["http://localhost:6333", "http://127.0.0.1:6333"])
def test_sync_localhost_reuses_tcp_connection(url: str) -> None:
    client = QdrantClient(url=url, check_compatibility=False, trust_env=False)
    try:
        assert isinstance(client._client, QdrantRemote)
        backend = _CountingMockBackend([_OK_HTTP11_RESPONSE] * 5)
        client._client.openapi_client.client._client._transport._pool._network_backend = backend

        for _ in range(5):
            assert client.get_collections().collections == []

        assert backend.connect_count == 1
    finally:
        client.close()


def test_sync_localhost_explicit_zero_keepalive_opens_new_connections() -> None:
    client = QdrantClient(
        url="http://127.0.0.1:6333",
        limits=httpx.Limits(max_keepalive_connections=0),
        check_compatibility=False,
        trust_env=False,
    )
    try:
        assert isinstance(client._client, QdrantRemote)
        backend = _CountingMockBackend([_OK_HTTP11_RESPONSE] * 5)
        client._client.openapi_client.client._client._transport._pool._network_backend = backend

        for _ in range(5):
            assert client.get_collections().collections == []

        assert backend.connect_count == 5
    finally:
        client.close()


@pytest.mark.parametrize("url", ["http://localhost:6333", "http://127.0.0.1:6333"])
def test_async_localhost_reuses_tcp_connection(url: str) -> None:
    async def _run() -> None:
        client = AsyncQdrantClient(url=url, check_compatibility=False, trust_env=False)
        try:
            assert isinstance(client._client, AsyncQdrantRemote)
            backend = _AsyncCountingMockBackend([_OK_HTTP11_RESPONSE] * 5)
            pool = client._client.openapi_client.client._async_client._transport._pool
            pool._network_backend = backend

            for _ in range(5):
                assert (await client.get_collections()).collections == []

            assert backend.connect_count == 1
        finally:
            await client.close()

    asyncio.run(_run())
