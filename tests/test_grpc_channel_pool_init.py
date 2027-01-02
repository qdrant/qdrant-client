import asyncio
from typing import Any
from unittest.mock import MagicMock

import pytest

import qdrant_client.async_qdrant_remote as async_remote_module
import qdrant_client.qdrant_remote as sync_remote_module
from qdrant_client.async_qdrant_remote import AsyncQdrantRemote
from qdrant_client.qdrant_remote import QdrantRemote


def _make_stub_remote(remote_cls: type[Any], pool_size: int = 3) -> Any:
    remote = object.__new__(remote_cls)
    remote._closed = False
    remote._grpc_channel_pool = []
    remote._pool_size = pool_size
    remote._host = "localhost"
    remote._grpc_port = 6334
    remote._https = False
    remote._grpc_headers = []
    remote._grpc_options = {}
    remote._grpc_compression = None
    remote._auth_token_provider = None
    return remote


def test_sync_init_grpc_channel_closes_partial_pool_on_failure(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    remote = _make_stub_remote(QdrantRemote, pool_size=3)
    ch1 = MagicMock()
    ch1.close.side_effect = OSError("close failed")
    ch2 = MagicMock()
    channels = [ch1, ch2]

    def fake_get_channel(**kwargs: Any) -> Any:
        if channels:
            return channels.pop(0)
        raise ConnectionError("third channel failed")

    monkeypatch.setattr(sync_remote_module, "get_channel", fake_get_channel)

    with pytest.raises(RuntimeError, match="third channel failed"):
        remote._init_grpc_channel()

    ch1.close.assert_called_once()
    ch2.close.assert_called_once()
    assert remote._grpc_channel_pool == []


def test_async_init_grpc_channel_closes_partial_pool_in_running_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    closed: list[str] = []

    class _FakeAsyncChannel:
        def __init__(self, name: str) -> None:
            self.name = name

        async def close(self) -> None:
            closed.append(self.name)

    channels = [_FakeAsyncChannel("ch1"), _FakeAsyncChannel("ch2")]

    def fake_get_channel(**kwargs: Any) -> Any:
        if channels:
            return channels.pop(0)
        raise ConnectionError("third async channel failed")

    monkeypatch.setattr(async_remote_module, "get_channel", fake_get_channel)

    async def run() -> None:
        remote = _make_stub_remote(AsyncQdrantRemote, pool_size=3)
        with pytest.raises(RuntimeError, match="third async channel failed"):
            remote._init_grpc_channel()
        # Allow scheduled close tasks to finish.
        await asyncio.sleep(0)
        assert remote._grpc_channel_pool == []

    asyncio.run(run())
    assert closed == ["ch1", "ch2"]


def test_async_init_grpc_channel_defers_close_without_running_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    closed: list[str] = []

    class _FakeAsyncChannel:
        def __init__(self, name: str) -> None:
            self.name = name

        async def close(self, grace: float | None = None) -> None:
            closed.append(self.name)

    channels = [_FakeAsyncChannel("ch1"), _FakeAsyncChannel("ch2")]

    def fake_get_channel(**kwargs: Any) -> Any:
        if channels:
            return channels.pop(0)
        raise ConnectionError("third async channel failed")

    monkeypatch.setattr(async_remote_module, "get_channel", fake_get_channel)
    remote = _make_stub_remote(AsyncQdrantRemote, pool_size=3)
    remote._pending_grpc_channels_to_close = []
    remote.openapi_client = MagicMock()
    remote.openapi_client.aclose = MagicMock()

    async def _noop_aclose() -> None:
        pass

    remote.openapi_client.aclose.side_effect = _noop_aclose

    with pytest.raises(RuntimeError, match="third async channel failed"):
        remote._init_grpc_channel()

    assert remote._grpc_channel_pool == []
    assert len(remote._pending_grpc_channels_to_close) == 2
    assert closed == []

    asyncio.run(remote.close())
    assert closed == ["ch1", "ch2"]
    assert remote._pending_grpc_channels_to_close == []
