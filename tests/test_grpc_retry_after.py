import asyncio
from collections.abc import Iterator
from typing import Any
from unittest.mock import Mock

import grpc
import grpc._channel as grpc_channel
import grpc._interceptor as grpc_interceptor
import pytest
from grpc._cython import cygrpc

from qdrant_client.common.client_exceptions import ResourceExhaustedResponse
from qdrant_client.connection import header_adder_async_interceptor, header_adder_interceptor


@pytest.fixture
def metadata_event_loop() -> Iterator[asyncio.AbstractEventLoop]:
    loop = asyncio.new_event_loop()
    try:
        yield loop
    finally:
        loop.close()


def rpc_error(delay: str | None) -> grpc_channel._InactiveRpcError:
    trailing = () if delay is None else (cygrpc._Metadatum("retry-after", delay),)
    state = grpc_channel._RPCState(
        (), (), trailing, grpc.StatusCode.RESOURCE_EXHAUSTED, "rate limited"
    )
    return grpc_channel._InactiveRpcError(state)


def sync_call(error: grpc.RpcError | None, request: Any) -> Any:
    transport = Mock()
    if error is not None:
        transport.with_call.side_effect = error
    else:
        call = Mock(spec=grpc.Call)
        call.code.return_value = grpc.StatusCode.OK
        transport.with_call.return_value = (request, call)
    callable_ = grpc_interceptor._UnaryUnaryMultiCallable(
        lambda method: transport, "/qdrant.Points/Upsert", header_adder_interceptor([])
    )
    return callable_(request)


@pytest.mark.parametrize("delay", ["0", "3"])
def test_sync_rate_limit_preserves_zero_and_positive_delays(delay: str) -> None:
    error = rpc_error(delay)

    with pytest.raises(ResourceExhaustedResponse) as caught:
        sync_call(error, object())

    assert caught.value.retry_after_s == int(delay)
    assert caught.value.message == "rate limited"


@pytest.mark.parametrize("delay", [None, "invalid"])
def test_sync_missing_or_invalid_retry_after_keeps_rpc_error(delay: str | None) -> None:
    error = rpc_error(delay)

    with pytest.raises(grpc_channel._InactiveRpcError) as caught:
        sync_call(error, object())

    assert caught.value is error


def test_sync_success_keeps_the_actual_result() -> None:
    result = object()

    assert sync_call(None, result) is result


async def async_call(error: grpc.aio.AioRpcError | None, request: Any) -> Any:
    async def response() -> Any:
        if error is not None:
            raise error
        return request

    async def continuation(details: grpc.aio.ClientCallDetails, value: Any) -> Any:
        assert value is request
        return response()

    details = grpc.aio.ClientCallDetails(b"/qdrant.Points/Upsert", None, None, None, None)
    interceptor = header_adder_async_interceptor([])
    return await interceptor.intercept_unary_unary(continuation, details, request)


def async_rpc_error(delay: str | None) -> grpc.aio.AioRpcError:
    metadata = grpc.aio.Metadata() if delay is None else grpc.aio.Metadata(("retry-after", delay))
    return grpc.aio.AioRpcError(
        grpc.StatusCode.RESOURCE_EXHAUSTED,
        grpc.aio.Metadata(),
        metadata,
        "rate limited",
    )


@pytest.mark.parametrize("delay", ["0", "3"])
def test_async_rate_limit_preserves_zero_and_positive_delays(
    delay: str, metadata_event_loop: asyncio.AbstractEventLoop
) -> None:
    error = async_rpc_error(delay)

    with pytest.raises(ResourceExhaustedResponse) as caught:
        metadata_event_loop.run_until_complete(async_call(error, object()))

    assert caught.value.retry_after_s == int(delay)
    assert caught.value.message == "rate limited"


@pytest.mark.parametrize("delay", [None, "invalid"])
def test_async_missing_or_invalid_retry_after_keeps_rpc_error(
    delay: str | None, metadata_event_loop: asyncio.AbstractEventLoop
) -> None:
    error = async_rpc_error(delay)

    with pytest.raises(grpc.aio.AioRpcError) as caught:
        metadata_event_loop.run_until_complete(async_call(error, object()))

    assert caught.value is error


def test_async_success_keeps_the_actual_result(
    metadata_event_loop: asyncio.AbstractEventLoop,
) -> None:
    result = object()

    assert metadata_event_loop.run_until_complete(async_call(None, result)) is result
