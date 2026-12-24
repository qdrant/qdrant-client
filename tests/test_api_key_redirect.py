import httpx
import pytest

from qdrant_client import AsyncQdrantClient, QdrantClient, models
from qdrant_client.auth.redirect_guard import keeps_api_key

OK_BODY = {"result": {"collections": []}, "status": "ok", "time": 0.0}
UPSERT_BODY = {"result": {"operation_id": 0, "status": "completed"}, "status": "ok", "time": 0.0}


def make_transport(redirect_to: str, seen: dict[str, httpx.Headers]) -> httpx.MockTransport:
    def handler(request: httpx.Request) -> httpx.Response:
        seen[request.url.host + request.url.path] = request.headers
        if request.url.host == "qdrant.example.com":
            location = redirect_to + request.url.raw_path.decode()
            return httpx.Response(307, headers={"Location": location})
        body = OK_BODY if request.method == "GET" else UPSERT_BODY
        return httpx.Response(200, json=body)

    return httpx.MockTransport(handler)


def make_client(transport: httpx.MockTransport, **kwargs) -> QdrantClient:
    return QdrantClient(
        url="https://qdrant.example.com",
        api_key="secret",
        check_compatibility=False,
        follow_redirects=True,
        transport=transport,
        **kwargs,
    )


def test_api_key_is_not_sent_to_another_host_after_redirect():
    seen: dict[str, httpx.Headers] = {}
    client = make_client(make_transport("https://other.example.com", seen))
    client.get_collections()
    assert seen["qdrant.example.com/collections"]["api-key"] == "secret"
    assert "api-key" not in seen["other.example.com/collections"]


def test_api_key_header_is_not_sent_to_another_host_after_redirect():
    seen: dict[str, httpx.Headers] = {}
    client = QdrantClient(
        url="https://qdrant.example.com",
        headers={"Api-Key": "secret"},
        check_compatibility=False,
        follow_redirects=True,
        transport=make_transport("https://other.example.com", seen),
    )
    client.get_collections()
    assert "api-key" not in seen["other.example.com/collections"]


def test_api_key_is_not_sent_to_another_host_after_redirect_in_uploads():
    seen: dict[str, httpx.Headers] = {}
    client = make_client(make_transport("https://other.example.com", seen))
    client.upload_points("test", [models.PointStruct(id=1, vector=[1.0])], parallel=1)
    assert "api-key" not in seen["other.example.com/collections/test/points"]


def test_user_event_hooks_are_kept():
    seen: dict[str, httpx.Headers] = {}
    hooked: list[str] = []
    client = make_client(
        make_transport("https://other.example.com", seen),
        event_hooks={"request": [lambda request: hooked.append(request.url.host)]},
    )
    client.get_collections()
    assert hooked == ["qdrant.example.com", "other.example.com"]
    assert "api-key" not in seen["other.example.com/collections"]


@pytest.mark.asyncio
async def test_async_api_key_is_not_sent_to_another_host_after_redirect():
    seen: dict[str, httpx.Headers] = {}
    client = AsyncQdrantClient(
        url="https://qdrant.example.com",
        api_key="secret",
        check_compatibility=False,
        follow_redirects=True,
        transport=make_transport("https://other.example.com", seen),
    )
    await client.get_collections()
    assert "api-key" not in seen["other.example.com/collections"]
    await client.close()


@pytest.mark.parametrize(
    "url, kept",
    [
        ("https://qdrant.example.com/collections", True),
        ("https://qdrant.example.com:443/collections", True),
        ("https://qdrant.example.com:6333/collections", False),
        ("http://qdrant.example.com/collections", False),
        ("https://other.example.com/collections", False),
    ],
)
def test_keeps_api_key(url: str, kept: bool):
    assert keeps_api_key(httpx.URL("https://qdrant.example.com"), httpx.URL(url)) is kept


def test_keeps_api_key_on_https_upgrade():
    base = httpx.URL("http://qdrant.example.com")
    assert keeps_api_key(base, httpx.URL("https://qdrant.example.com/collections"))
    assert not keeps_api_key(base, httpx.URL("https://other.example.com/collections"))
