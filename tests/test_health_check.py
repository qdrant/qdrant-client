import httpx
import pytest

from qdrant_client import AsyncQdrantClient, QdrantClient
from qdrant_client.async_qdrant_remote import AsyncQdrantRemote
from qdrant_client.local.async_qdrant_local import AsyncQdrantLocal
from qdrant_client.local.qdrant_local import QdrantLocal
from qdrant_client.qdrant_remote import QdrantRemote


@pytest.mark.parametrize("client_type", [QdrantClient, QdrantRemote, QdrantLocal])
def test_uninitialized_client_is_not_healthy(client_type):
    client = client_type.__new__(client_type)
    assert client.health_check() is False


@pytest.mark.asyncio
@pytest.mark.parametrize("client_type", [AsyncQdrantClient, AsyncQdrantRemote, AsyncQdrantLocal])
async def test_uninitialized_async_client_is_not_healthy(client_type):
    client = client_type.__new__(client_type)
    assert await client.health_check() is False


def test_local_health_check():
    client = QdrantClient(":memory:")
    try:
        assert client.health_check() is True
    finally:
        client.close()
    assert client.health_check() is False


@pytest.mark.asyncio
async def test_async_local_health_check():
    client = AsyncQdrantClient(":memory:")
    try:
        assert await client.health_check() is True
    finally:
        await client.close()
    assert await client.health_check() is False


@pytest.fixture(
    params=[
        (200, b"healthz check passed", True),
        (200, b"null", True),
        (202, b"\xff", True),
        (204, b"", True),
        (302, b"", False),
        (429, b"", False),
        (503, b"", False),
        (httpx.ConnectError, b"", False),
        (httpx.ReadTimeout, b"", False),
    ]
)
def probe(request):
    outcome, body, expected = request.param
    calls = []

    def handle(req: httpx.Request) -> httpx.Response:
        calls.append((req.method, req.url.path))
        if isinstance(outcome, int):
            return httpx.Response(outcome, content=body)
        raise outcome("unreachable", request=req)

    return httpx.MockTransport(handle), calls, expected


def test_remote_health_check(probe):
    transport, calls, expected = probe
    client = QdrantClient(
        url="http://localhost:6333/proxy",
        check_compatibility=False,
        prefer_grpc=True,
        transport=transport,
    )
    try:
        assert client.health_check() is expected
    finally:
        client.close()
    assert client.health_check() is False
    assert calls == [("GET", "/proxy/healthz")]


@pytest.mark.asyncio
async def test_async_remote_health_check(probe):
    transport, calls, expected = probe
    client = AsyncQdrantClient(
        url="http://localhost:6333/proxy",
        check_compatibility=False,
        prefer_grpc=True,
        transport=transport,
    )
    try:
        assert await client.health_check() is expected
    finally:
        await client.close()
    assert await client.health_check() is False
    assert calls == [("GET", "/proxy/healthz")]
