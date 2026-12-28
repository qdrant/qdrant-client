from functools import partial
from typing import Any, Awaitable, Callable, Dict, Generic, Optional, Type, TypeVar, overload
from urllib.parse import quote, urljoin

from httpx import URL, AsyncClient, Client, Request, Response
from pydantic import ValidationError
from qdrant_client.common.client_exceptions import ResourceExhaustedResponse
from qdrant_client.common.response_parsing import parse_response
from qdrant_client.http.api.aliases_api import AsyncAliasesApi, SyncAliasesApi
from qdrant_client.http.api.beta_api import AsyncBetaApi, SyncBetaApi
from qdrant_client.http.api.collections_api import AsyncCollectionsApi, SyncCollectionsApi
from qdrant_client.http.api.distributed_api import AsyncDistributedApi, SyncDistributedApi
from qdrant_client.http.api.indexes_api import AsyncIndexesApi, SyncIndexesApi
from qdrant_client.http.api.points_api import AsyncPointsApi, SyncPointsApi
from qdrant_client.http.api.quotas_api import AsyncQuotasApi, SyncQuotasApi
from qdrant_client.http.api.search_api import AsyncSearchApi, SyncSearchApi
from qdrant_client.http.api.service_api import AsyncServiceApi, SyncServiceApi
from qdrant_client.http.api.snapshots_api import AsyncSnapshotsApi, SyncSnapshotsApi
from qdrant_client.http.exceptions import ResponseHandlingException, UnexpectedResponse

ClientT = TypeVar("ClientT", bound="ApiClient")
AsyncClientT = TypeVar("AsyncClientT", bound="AsyncApiClient")


def _parse_retry_after(response: Response) -> Optional[int]:
    retry_after = response.headers.get("Retry-After")
    if not retry_after:
        return None
    value = retry_after.strip()
    if not (value.isascii() and value.isdigit()):
        return None
    return int(value)


class AsyncApis(Generic[AsyncClientT]):
    def __init__(self, host: str, **kwargs: Any):
        self.client = AsyncApiClient(host, **kwargs)

        self.aliases_api = AsyncAliasesApi(self.client)
        self.beta_api = AsyncBetaApi(self.client)
        self.collections_api = AsyncCollectionsApi(self.client)
        self.distributed_api = AsyncDistributedApi(self.client)
        self.indexes_api = AsyncIndexesApi(self.client)
        self.points_api = AsyncPointsApi(self.client)
        self.quotas_api = AsyncQuotasApi(self.client)
        self.search_api = AsyncSearchApi(self.client)
        self.service_api = AsyncServiceApi(self.client)
        self.snapshots_api = AsyncSnapshotsApi(self.client)

    async def aclose(self) -> None:
        await self.client.aclose()


class SyncApis(Generic[ClientT]):
    def __init__(self, host: str, **kwargs: Any):
        self.client = ApiClient(host, **kwargs)

        self.aliases_api = SyncAliasesApi(self.client)
        self.beta_api = SyncBetaApi(self.client)
        self.collections_api = SyncCollectionsApi(self.client)
        self.distributed_api = SyncDistributedApi(self.client)
        self.indexes_api = SyncIndexesApi(self.client)
        self.points_api = SyncPointsApi(self.client)
        self.quotas_api = SyncQuotasApi(self.client)
        self.search_api = SyncSearchApi(self.client)
        self.service_api = SyncServiceApi(self.client)
        self.snapshots_api = SyncSnapshotsApi(self.client)

    def close(self) -> None:
        self.client.close()

    def __enter__(self) -> "SyncApis[ClientT]":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()


T = TypeVar("T")
Send = Callable[[Request], Response]
SendAsync = Callable[[Request], Awaitable[Response]]
MiddlewareT = Callable[[Request, Send], Response]
AsyncMiddlewareT = Callable[[Request, SendAsync], Awaitable[Response]]


def quote_path_params(path_params: Dict[str, Any]) -> Dict[str, str]:
    # each path param is a single URL segment, so reserved characters have to be escaped,
    # otherwise a name like `example/collection1` would change the path of the request
    quoted_params = {}
    for name, value in path_params.items():
        value = str(value)
        # `.` and `..` are resolved as dot segments by urljoin, moving the request to a parent path,
        # e.g. deleting a payload index `..` would delete the whole collection
        if value in (".", ".."):
            raise ValueError(f"{name} can't be {value!r}")
        quoted_params[name] = quote(value, safe="")
    return quoted_params


def drop_api_key_on_redirect(host: URL, request: Request) -> None:
    """On a redirect to another host, httpx drops only the Authorization header, and keeps api-key"""
    url = request.url
    if url.host != host.host or url.port != host.port or url.scheme not in (host.scheme, "https"):
        request.headers.pop("api-key", None)


async def async_drop_api_key_on_redirect(host: URL, request: Request) -> None:
    drop_api_key_on_redirect(host, request)


class ApiClient:
    def __init__(self, host: str, **kwargs: Any) -> None:
        self.host = host
        self.middleware: MiddlewareT = BaseMiddleware()
        self._client = Client(**kwargs)
        if self._client.follow_redirects:
            self._client.event_hooks["request"].append(partial(drop_api_key_on_redirect, URL(host)))

    @overload
    def request(
        self, *, type_: Type[T], method: str, url: str, path_params: Dict[str, Any] = None, **kwargs: Any
    ) -> T: ...

    @overload  # noqa F811
    def request(
        self, *, type_: None, method: str, url: str, path_params: Dict[str, Any] = None, **kwargs: Any
    ) -> None: ...

    def request(  # noqa F811
        self, *, type_: Any, method: str, url: str, path_params: Dict[str, Any] = None, **kwargs: Any
    ) -> Any:
        if path_params is None:
            path_params = {}

        host = self.host if self.host.endswith("/") else self.host + "/"
        url = url[1:] if url.startswith("/") else url
        # in order to do a correct join, url join requires base_url to end with /, and url to not start with /,
        # since url is treated as an absolute path and might truncate prefix in base_url
        url = urljoin(host, url.format(**quote_path_params(path_params)))
        if "params" in kwargs and "timeout" in kwargs["params"]:
            kwargs["timeout"] = int(kwargs["params"]["timeout"])
        request = self._client.build_request(method, url, **kwargs)
        return self.send(request, type_)

    def send(self, request: Request, type_: Type[T]) -> T:
        response = self.middleware(request, self.send_inner)

        if response.status_code == 429:
            retry_after_s = _parse_retry_after(response)
            if retry_after_s is not None:
                try:
                    resp = response.json()
                    message = resp["status"]["error"] if resp["status"] and resp["status"]["error"] else ""
                except Exception:
                    message = ""
                raise ResourceExhaustedResponse(message, retry_after_s)

        if response.status_code in [200, 201, 202]:
            try:
                return parse_response(response.content, type_)
            except ValidationError as e:
                raise ResponseHandlingException(e)
        raise UnexpectedResponse.for_response(response)

    def send_inner(self, request: Request) -> Response:
        try:
            response = self._client.send(request)
        except Exception as e:
            raise ResponseHandlingException(e)
        return response

    def close(self) -> None:
        self._client.close()

    def add_middleware(self, middleware: MiddlewareT) -> None:
        current_middleware = self.middleware

        def new_middleware(request: Request, call_next: Send) -> Response:
            def inner_send(request: Request) -> Response:
                return current_middleware(request, call_next)

            return middleware(request, inner_send)

        self.middleware = new_middleware


class AsyncApiClient:
    def __init__(self, host: str = None, **kwargs: Any) -> None:
        self.host = host
        self.middleware: AsyncMiddlewareT = BaseAsyncMiddleware()
        self._async_client = AsyncClient(**kwargs)
        if self._async_client.follow_redirects:
            self._async_client.event_hooks["request"].append(partial(async_drop_api_key_on_redirect, URL(host)))

    @overload
    async def request(
        self, *, type_: Type[T], method: str, url: str, path_params: Dict[str, Any] = None, **kwargs: Any
    ) -> T: ...

    @overload  # noqa F811
    async def request(
        self, *, type_: None, method: str, url: str, path_params: Dict[str, Any] = None, **kwargs: Any
    ) -> None: ...

    async def request(  # noqa F811
        self, *, type_: Any, method: str, url: str, path_params: Dict[str, Any] = None, **kwargs: Any
    ) -> Any:
        if path_params is None:
            path_params = {}

        host = self.host if self.host.endswith("/") else self.host + "/"
        url = url[1:] if url.startswith("/") else url
        # in order to do a correct join, url join requires base_url to end with /, and url to not start with /,
        # since url is treated as an absolute path and might truncate prefix in base_url
        url = urljoin(host, url.format(**quote_path_params(path_params)))
        if "params" in kwargs and "timeout" in kwargs["params"]:
            kwargs["timeout"] = int(kwargs["params"]["timeout"])
        request = self._async_client.build_request(method, url, **kwargs)
        return await self.send(request, type_)

    async def send(self, request: Request, type_: Type[T]) -> T:
        response = await self.middleware(request, self.send_inner)

        if response.status_code == 429:
            retry_after_s = _parse_retry_after(response)
            if retry_after_s is not None:
                try:
                    resp = response.json()
                    message = resp["status"]["error"] if resp["status"] and resp["status"]["error"] else ""
                except Exception:
                    message = ""
                raise ResourceExhaustedResponse(message, retry_after_s)

        if response.status_code in [200, 201, 202]:
            try:
                return parse_response(response.content, type_)
            except ValidationError as e:
                raise ResponseHandlingException(e)
        raise UnexpectedResponse.for_response(response)

    async def send_inner(self, request: Request) -> Response:
        try:
            response = await self._async_client.send(request)
        except Exception as e:
            raise ResponseHandlingException(e)
        return response

    async def aclose(self) -> None:
        await self._async_client.aclose()

    def add_middleware(self, middleware: AsyncMiddlewareT) -> None:
        current_middleware = self.middleware

        async def new_middleware(request: Request, call_next: SendAsync) -> Response:
            async def inner_send(request: Request) -> Response:
                return await current_middleware(request, call_next)

            return await middleware(request, inner_send)

        self.middleware = new_middleware


class BaseAsyncMiddleware:
    async def __call__(self, request: Request, call_next: SendAsync) -> Response:
        return await call_next(request)


class BaseMiddleware:
    def __call__(self, request: Request, call_next: Send) -> Response:
        return call_next(request)
