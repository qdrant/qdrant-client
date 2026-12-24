# TODO: backward compatibility with httpx, drop this file and the httpx dev dependency in 1.23.0
import asyncio
import pickle
from typing import Any, Iterator

import httpx
import httpx2
import pytest

from qdrant_client import AsyncQdrantClient, QdrantClient
from qdrant_client.common import client_warnings
from qdrant_client.common.httpx_compat import to_httpx_error
from qdrant_client.http.exceptions import ResponseHandlingException

URL = "http://qdrant.test:6333"


class ChallengeAuth(httpx.Auth):
    """Answers a challenge from the body of the first response, like token refresh flows do."""

    requires_request_body = True
    requires_response_body = True

    def auth_flow(self, request: httpx.Request) -> Iterator[httpx.Request]:
        response = yield request
        if response.status_code == 401:
            request.headers["x-answer"] = f"{response.json()['challenge']}-{len(request.content)}"
            yield request


def respond(request: httpx.Request) -> httpx.Response:
    """A server that lets only answered challenges create the collection."""
    assert isinstance(request, httpx.Request)
    if request.headers.get("x-answer") != f"secret-{len(request.content)}":
        return httpx.Response(401, json={"challenge": "secret"})
    return httpx.Response(200, json={"result": True, "status": "ok", "time": 0})


def client_args(**kwargs: Any) -> dict[str, Any]:
    return {"url": URL, "check_compatibility": False, **kwargs}


def test_httpx_auth_and_transport() -> None:
    client_warnings.SEEN_MESSAGES.clear()
    with pytest.warns(DeprecationWarning, match="auth, transport"):
        client = QdrantClient(
            **client_args(auth=ChallengeAuth(), transport=httpx.MockTransport(respond))
        )
    assert client.create_collection("test", vectors_config={})
    client.close()

    client = QdrantClient(
        **client_args(auth=ChallengeAuth(), mounts={"http://": httpx.MockTransport(respond)})
    )
    assert client.create_collection("test", vectors_config={})
    client.close()


def test_httpx_auth_and_transport_async() -> None:
    async def create_collection() -> bool:
        client = AsyncQdrantClient(
            **client_args(auth=ChallengeAuth(), transport=httpx.MockTransport(respond))
        )
        created = await client.create_collection("test", vectors_config={})
        await client.close()
        return created

    assert asyncio.run(create_collection())


def test_httpx_auth_gets_the_redirected_request() -> None:
    seen = []

    class RecordingAuth(httpx.Auth):
        def auth_flow(self, request: httpx.Request) -> Iterator[httpx.Request]:
            response = yield request
            seen.append((str(response.request.url), response.extensions.get("peer")))

    def redirect(request: httpx.Request) -> httpx.Response:
        if request.url.host == "qdrant.test":
            return httpx.Response(307, headers={"location": "http://moved.test/collections"})
        result = {"result": {"collections": []}, "status": "ok", "time": 0}
        return httpx.Response(200, json=result, extensions={"peer": "moved"})

    transport = httpx.MockTransport(redirect)
    args = client_args(auth=RecordingAuth(), transport=transport, follow_redirects=True)

    QdrantClient(**args).get_collections()
    asyncio.run(AsyncQdrantClient(**args).get_collections())
    assert seen == [("http://moved.test/collections", "moved")] * 2


def test_httpx_cookies_are_copied() -> None:
    cookies = httpx.Cookies({"session": "1"})
    first, second = (QdrantClient(**client_args(cookies=cookies)) for _ in range(2))
    first.http.client._client.cookies.set("other", "2")

    assert dict(second.http.client._client.cookies) == {"session": "1"}
    assert dict(cookies) == {"session": "1"}


def test_httpx_cookies_and_proxy_url() -> None:
    client = QdrantClient(
        **client_args(cookies=httpx.Cookies({"session": "1"}), proxy=httpx.URL("http://proxy:80"))
    )
    # the proxy is parsed when the client is created
    request = client.http.client._client.build_request("GET", URL)
    assert request.headers["cookie"] == "session=1"


def test_httpx_transport_error_has_the_request() -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    client = QdrantClient(**client_args(transport=httpx.MockTransport(refuse)))
    with pytest.raises(ResponseHandlingException) as exc_info:
        client.get_collections()
    assert isinstance(exc_info.value.source, httpx.ConnectError)
    assert str(exc_info.value.source.request.url) == f"{URL}/collections"


def test_httpx2_objects_are_not_adapted() -> None:
    auth = httpx2.BasicAuth("user", "password")
    client = QdrantClient(**client_args(auth=auth))
    assert client._client._rest_args["auth"] is auth


def test_connection_error_is_an_httpx_error() -> None:
    # nothing listens on port 1
    client = QdrantClient(url="http://127.0.0.1:1", check_compatibility=False)
    with pytest.raises(ResponseHandlingException) as exc_info:
        client.get_collections()

    # errors raised in upload workers are pickled to reach the parent process
    for error in (exc_info.value, pickle.loads(pickle.dumps(exc_info.value))):
        assert isinstance(error.source, httpx.ConnectError)
        assert isinstance(error.source, httpx2.ConnectError)
        assert str(error.source) == str(exc_info.value.source)
        assert str(error.source.request.url) == "http://127.0.0.1:1/collections"


def test_other_errors_are_kept() -> None:
    error = ValueError("not from httpx2")
    assert to_httpx_error(error) is error
