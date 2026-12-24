"""Lets users who pass httpx objects to the client keep doing so, now that it is built on httpx2.

httpx2 is a fork of httpx: the two behave the same, but their types are unrelated. httpx isn't a
dependency of the client, so it's only looked up among the modules that are already imported: if
it isn't there, there are no httpx objects to convert, and nobody to catch httpx exceptions.
"""

# TODO: backward compatibility with httpx, drop this module in 1.23.0

import sys
from contextlib import contextmanager
from typing import Any, AsyncIterator, Iterator

import httpx2

from qdrant_client.common.client_warnings import show_warning_once


def _get_httpx() -> Any:
    httpx = sys.modules.get("httpx")
    # after `httpx2.alias_httpx()`, `httpx` is httpx2 itself
    if httpx is None or getattr(httpx, "Auth", None) in (None, httpx2.Auth):
        return None
    return httpx


def _convert_stream(stream: Any, library: Any) -> Any:
    class Stream(library.SyncByteStream, library.AsyncByteStream):
        def __iter__(self) -> Iterator[bytes]:
            yield from stream

        async def __aiter__(self) -> AsyncIterator[bytes]:
            async for part in stream:
                yield part

        def close(self) -> None:
            stream.close()

        async def aclose(self) -> None:
            await stream.aclose()

    return Stream()


def _convert_request(request: Any, library: Any) -> Any:
    converted = library.Request(
        request.method,
        str(request.url),
        headers=request.headers.raw,
        stream=_convert_stream(request.stream, library),
        extensions=request.extensions,
    )
    if hasattr(request, "_content"):  # the body is in memory, so `content` is available as well
        converted.read()
    return converted


def _decoded_headers(response: Any) -> list[tuple[bytes, bytes]]:
    # the content is already decoded, so the headers that describe its encoding don't apply
    return [
        (key, value)
        for key, value in response.headers.raw
        if key.lower() not in (b"content-encoding", b"content-length", b"transfer-encoding")
    ]


def _to_httpx_response(response: httpx2.Response, request: Any, httpx: Any) -> Any:
    return httpx.Response(
        response.status_code,
        headers=_decoded_headers(response),
        content=response.content,
        request=request,
        extensions=response.extensions,
    )


@contextmanager
def _add_request_to_errors(request: Any, httpx: Any) -> Iterator[None]:
    # transports raise errors without the request, the httpx client adds it
    try:
        yield
    except httpx.RequestError as error:
        error.request = request
        raise


class _ResponseStream(httpx2.SyncByteStream, httpx2.AsyncByteStream):
    def __init__(self, stream: Any, request: Any, httpx: Any) -> None:
        self._stream = stream
        self._request = request
        self._httpx = httpx

    def __iter__(self) -> Iterator[bytes]:
        with _add_request_to_errors(self._request, self._httpx):
            yield from self._stream

    async def __aiter__(self) -> AsyncIterator[bytes]:
        with _add_request_to_errors(self._request, self._httpx):
            async for part in self._stream:
                yield part

    def close(self) -> None:
        self._stream.close()

    async def aclose(self) -> None:
        await self._stream.aclose()


def _to_httpx2_response(response: Any, request: Any, httpx: Any) -> httpx2.Response:
    if hasattr(response, "_content"):  # already read by the transport, the stream is exhausted
        return httpx2.Response(
            response.status_code,
            headers=_decoded_headers(response),
            content=response.content,
            extensions=response.extensions,
        )
    return httpx2.Response(
        response.status_code,
        headers=response.headers.raw,
        stream=_ResponseStream(response.stream, request, httpx),
        extensions=response.extensions,
    )


class HttpxAuthAdapter(httpx2.Auth):
    """Runs the flow of an `httpx.Auth` on httpx requests and responses."""

    def __init__(self, auth: Any) -> None:
        self._auth = auth

    def sync_auth_flow(self, request: httpx2.Request) -> Any:
        import httpx

        httpx_request = _convert_request(request, httpx)
        flow = self._auth.sync_auth_flow(httpx_request)
        try:
            httpx_request = next(flow)
            while True:
                sent_request = _convert_request(httpx_request, httpx2)
                response = yield sent_request
                response.read()
                if response.request is not sent_request:  # redirected
                    httpx_request = _convert_request(response.request, httpx)
                httpx_request = flow.send(_to_httpx_response(response, httpx_request, httpx))
        except StopIteration:
            return
        finally:
            flow.close()

    async def async_auth_flow(self, request: httpx2.Request) -> Any:
        import httpx

        httpx_request = _convert_request(request, httpx)
        flow = self._auth.async_auth_flow(httpx_request)
        try:
            httpx_request = await flow.__anext__()
            while True:
                sent_request = _convert_request(httpx_request, httpx2)
                response = yield sent_request
                await response.aread()
                if response.request is not sent_request:  # redirected
                    httpx_request = _convert_request(response.request, httpx)
                httpx_request = await flow.asend(
                    _to_httpx_response(response, httpx_request, httpx)
                )
        except StopAsyncIteration:
            return
        finally:
            await flow.aclose()


class HttpxTransportAdapter(httpx2.BaseTransport, httpx2.AsyncBaseTransport):
    """Sends requests with an `httpx.BaseTransport` or an `httpx.AsyncBaseTransport`."""

    def __init__(self, transport: Any) -> None:
        self._transport = transport

    def handle_request(self, request: httpx2.Request) -> httpx2.Response:
        import httpx

        httpx_request = _convert_request(request, httpx)
        with _add_request_to_errors(httpx_request, httpx):
            response = self._transport.handle_request(httpx_request)
        return _to_httpx2_response(response, httpx_request, httpx)

    async def handle_async_request(self, request: httpx2.Request) -> httpx2.Response:
        import httpx

        httpx_request = _convert_request(request, httpx)
        with _add_request_to_errors(httpx_request, httpx):
            response = await self._transport.handle_async_request(httpx_request)
        return _to_httpx2_response(response, httpx_request, httpx)

    def close(self) -> None:
        self._transport.close()

    async def aclose(self) -> None:
        await self._transport.aclose()


def adapt_httpx_args(client_args: dict[str, Any]) -> dict[str, Any]:
    """Converts httpx objects among the arguments of an httpx2 client."""
    httpx = _get_httpx()
    if httpx is None:
        return client_args

    adapted = []

    def adapt(name: str, value: Any) -> Any:
        if isinstance(value, httpx.Auth):
            adapted.append(name)
            return HttpxAuthAdapter(value)
        if isinstance(value, (httpx.BaseTransport, httpx.AsyncBaseTransport)):
            adapted.append(name)
            return HttpxTransportAdapter(value)
        if isinstance(value, httpx.Cookies):
            adapted.append(name)
            return httpx2.Cookies(httpx.Cookies(value).jar)
        if isinstance(value, httpx.URL):
            adapted.append(name)
            return str(value)
        return value

    client_args = {name: adapt(name, value) for name, value in client_args.items()}
    if client_args.get("mounts"):
        client_args["mounts"] = {
            pattern: adapt("mounts", transport)
            for pattern, transport in client_args["mounts"].items()
        }

    if adapted:
        show_warning_once(
            message=f"httpx objects passed in {', '.join(sorted(set(adapted)))} are deprecated "
            "and will stop working in 1.23.0: the client is now built on httpx2, use the httpx2 "
            "classes instead.",
            category=DeprecationWarning,
            stacklevel=5,
        )
    return client_args


def to_httpx_error(error: Exception) -> Exception:
    """Makes an httpx2 error an instance of the matching httpx error as well."""
    httpx = _get_httpx()
    httpx_class = getattr(httpx, type(error).__name__, None)
    if not isinstance(error, httpx2.RequestError) or httpx_class is None:
        return error

    httpx2_class = type(error)

    def reduce(self: Any) -> tuple[Any, ...]:
        # the class is created here, so it can't be pickled by its name
        original = httpx2_class(str(self))
        original.__dict__.update(self.__dict__)
        return to_httpx_error, (original,)

    error_class = type(
        httpx2_class.__name__,
        (httpx2_class, httpx_class),
        {"__module__": httpx2_class.__module__, "__reduce__": reduce},
    )
    httpx_error = error_class(str(error))
    httpx_error.__dict__.update(error.__dict__)
    httpx_error.__cause__ = error.__cause__
    return httpx_error.with_traceback(error.__traceback__)
