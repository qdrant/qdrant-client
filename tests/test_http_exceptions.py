import asyncio
import pickle

import httpx
import pytest

from qdrant_client import models
from qdrant_client.common.client_exceptions import ResourceExhaustedResponse
from qdrant_client.http.api_client import ApiClient, AsyncApiClient
from qdrant_client.http.exceptions import UnexpectedResponse


def test_exceptions_survive_pickling() -> None:
    # Errors raised in a worker process are pickled to reach the parent process.
    # The client creates both of these with keyword arguments.
    unexpected = UnexpectedResponse.for_response(httpx.Response(404, content=b"Not found"))
    restored = pickle.loads(pickle.dumps(unexpected))
    assert restored.status_code == 404
    assert str(restored) == str(unexpected)

    exhausted = ResourceExhaustedResponse(message="Too many requests", retry_after_s=5)
    restored = pickle.loads(pickle.dumps(exhausted))
    assert restored.retry_after_s == 5
    assert str(restored) == str(exhausted)


@pytest.mark.parametrize("retry_after", ["Wed, 21 Oct 2026 07:28:00 GMT", "1.5", "-5", "1_000"])
def test_429_non_integer_retry_after_raises_unexpected_response(retry_after: str) -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            429,
            headers={"Retry-After": retry_after},
            json={"status": {"error": "Too many requests"}, "time": 0.0},
            request=req,
        )

    client = ApiClient("http://localhost:6333", transport=httpx.MockTransport(handler))
    try:
        with pytest.raises(UnexpectedResponse) as exc_info:
            client.request(type_=models.InlineResponse200, method="GET", url="/collections")
    finally:
        client.close()

    assert exc_info.value.status_code == 429
    assert exc_info.value.headers["Retry-After"] == retry_after
    assert b"Too many requests" in exc_info.value.content


@pytest.mark.parametrize("retry_after", ["Wed, 21 Oct 2026 07:28:00 GMT", "1.5", "-5", "1_000"])
def test_async_429_non_integer_retry_after_raises_unexpected_response(retry_after: str) -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            429,
            headers={"Retry-After": retry_after},
            json={"status": {"error": "Too many requests"}, "time": 0.0},
            request=req,
        )

    async def run() -> UnexpectedResponse:
        client = AsyncApiClient("http://localhost:6333", transport=httpx.MockTransport(handler))
        try:
            with pytest.raises(UnexpectedResponse) as exc_info:
                await client.request(type_=models.InlineResponse200, method="GET", url="/collections")
            return exc_info.value
        finally:
            await client._async_client.aclose()

    exc = asyncio.run(run())
    assert exc.status_code == 429
    assert exc.headers["Retry-After"] == retry_after
    assert b"Too many requests" in exc.content


@pytest.mark.parametrize("retry_after", ["0", "5"])
def test_429_integer_retry_after_raises_resource_exhausted(retry_after: str) -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            429,
            headers={"Retry-After": retry_after},
            json={"status": {"error": "Too many requests"}, "time": 0.0},
            request=req,
        )

    client = ApiClient("http://localhost:6333", transport=httpx.MockTransport(handler))
    try:
        with pytest.raises(ResourceExhaustedResponse) as exc_info:
            client.request(type_=models.InlineResponse200, method="GET", url="/collections")
    finally:
        client.close()

    assert exc_info.value.retry_after_s == int(retry_after)
    assert str(exc_info.value) == "Too many requests"


@pytest.mark.parametrize("retry_after", ["0", "5"])
def test_async_429_integer_retry_after_raises_resource_exhausted(retry_after: str) -> None:
    def handler(req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            429,
            headers={"Retry-After": retry_after},
            json={"status": {"error": "Too many requests"}, "time": 0.0},
            request=req,
        )

    async def run() -> ResourceExhaustedResponse:
        client = AsyncApiClient("http://localhost:6333", transport=httpx.MockTransport(handler))
        try:
            with pytest.raises(ResourceExhaustedResponse) as exc_info:
                await client.request(type_=models.InlineResponse200, method="GET", url="/collections")
            return exc_info.value
        finally:
            await client._async_client.aclose()

    exc = asyncio.run(run())
    assert exc.retry_after_s == int(retry_after)
    assert str(exc) == "Too many requests"
