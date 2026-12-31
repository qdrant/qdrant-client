import httpx
import pytest

from qdrant_client import AsyncQdrantClient, QdrantClient


def test_uninitialized_client_is_not_healthy():
    client = QdrantClient.__new__(QdrantClient)
    assert client.health_check() is False


@pytest.mark.asyncio
async def test_uninitialized_async_client_is_not_healthy():
    client = AsyncQdrantClient.__new__(AsyncQdrantClient)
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
        (200, True),
        (204, True),
        (302, False),
        (429, False),
        (503, False),
        (httpx.ConnectError, False),
        (httpx.ReadTimeout, False),
    ]
)
def probe(request):
    outcome, expected = request.param
    calls = []

    def handle(req: httpx.Request) -> httpx.Response:
        calls.append((req.method, req.url.path))
        if isinstance(outcome, int):
            return httpx.Response(outcome, text="healthz check passed" if outcome == 200 else "")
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
