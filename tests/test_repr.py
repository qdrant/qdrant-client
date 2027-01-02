from pathlib import Path
from typing import Any

import pytest

from qdrant_client import AsyncQdrantClient, QdrantClient


@pytest.mark.asyncio
@pytest.mark.parametrize("client_type", [QdrantClient, AsyncQdrantClient])
@pytest.mark.parametrize("in_memory", [True, False])
async def test_local_repr(
    client_type: type[QdrantClient] | type[AsyncQdrantClient], in_memory: bool, tmp_path: Path
) -> None:
    location = ":memory:" if in_memory else str(tmp_path / "my storage")
    client = client_type(":memory:") if in_memory else client_type(path=location)
    try:
        assert repr(client) == f"<{client_type.__name__} mode=local location={location!r}>"
        assert repr(client._client) == f"<{type(client._client).__name__} location={location!r}>"
    finally:
        if isinstance(client, AsyncQdrantClient):
            await client.close()
        else:
            client.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("client_type", [QdrantClient, AsyncQdrantClient])
@pytest.mark.parametrize(
    "options, scheme, address, prefer_grpc",
    [
        ({"location": "localhost:6333"}, "http", "localhost:6333", True),
        ({"host": "::1", "port": 8000}, "http", "[::1]:8000", False),
        ({"url": "https://example.com", "port": None}, "https", "example.com", False),
        (
            {
                "url": "https://user:password@example.com:443/private?token=secret",
                "api_key": "test-key",
                "headers": {"Authorization": "Bearer test-token"},
            },
            "https",
            "example.com:443",
            True,
        ),
    ],
)
async def test_remote_repr(
    client_type: type[QdrantClient] | type[AsyncQdrantClient],
    options: dict[str, Any],
    scheme: str,
    address: str,
    prefer_grpc: bool,
) -> None:
    client = client_type(**options, prefer_grpc=prefer_grpc, check_compatibility=False)
    try:
        connection = f"host={address!r} prefer_grpc={prefer_grpc}"
        assert repr(client) == f"<{client_type.__name__} mode=remote {connection}>"
        assert (
            repr(client._client)
            == f"<{type(client._client).__name__} scheme={scheme} {connection}>"
        )
    finally:
        if isinstance(client, AsyncQdrantClient):
            await client.close()
        else:
            client.close()
