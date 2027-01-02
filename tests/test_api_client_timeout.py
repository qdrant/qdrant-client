import asyncio
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import pytest

from qdrant_client.http.api_client import ApiClient, AsyncApiClient


@pytest.mark.parametrize(
    "raw_timeout, expected",
    [
        ("5", 5.0),
        (5, 5.0),
        (0.5, 0.5),
        ("0.5", 0.5),
        (1.5, 1.5),
        (0, 0.0),
    ],
)
def test_sync_api_client_preserves_fractional_timeout(
    raw_timeout: int | float | str, expected: float
) -> None:
    client = ApiClient(host="http://localhost:6333")
    captured: dict[str, Any] = {}

    def fake_build_request(method: str, url: str, **kwargs: Any) -> MagicMock:
        captured.update(kwargs)
        return MagicMock()

    client._client.build_request = MagicMock(side_effect=fake_build_request)
    client.send = MagicMock(return_value=None)

    client.request(type_=None, method="GET", url="/collections", params={"timeout": raw_timeout})

    assert captured["timeout"] == expected


@pytest.mark.parametrize("params", [None, {"timeout": None}, [("limit", "1")]])
def test_sync_api_client_skips_none_or_sequence_timeout(params: Any) -> None:
    client = ApiClient(host="http://localhost:6333")
    captured: dict[str, Any] = {}

    def fake_build_request(method: str, url: str, **kwargs: Any) -> MagicMock:
        captured.update(kwargs)
        return MagicMock()

    client._client.build_request = MagicMock(side_effect=fake_build_request)
    client.send = MagicMock(return_value=None)

    client.request(type_=None, method="GET", url="/collections", params=params)

    assert "timeout" not in captured
    assert captured["params"] == params


@pytest.mark.parametrize(
    "raw_timeout, expected",
    [
        ("5", 5.0),
        (0.5, 0.5),
        ("0.5", 0.5),
        (1.5, 1.5),
        (0, 0.0),
    ],
)
def test_async_api_client_preserves_fractional_timeout(
    raw_timeout: int | float | str, expected: float
) -> None:
    client = AsyncApiClient(host="http://localhost:6333")
    captured: dict[str, Any] = {}

    def fake_build_request(method: str, url: str, **kwargs: Any) -> MagicMock:
        captured.update(kwargs)
        return MagicMock()

    client._async_client.build_request = MagicMock(side_effect=fake_build_request)
    client.send = AsyncMock(return_value=None)

    asyncio.run(
        client.request(type_=None, method="GET", url="/collections", params={"timeout": raw_timeout})
    )

    assert captured["timeout"] == expected


@pytest.mark.parametrize("params", [None, {"timeout": None}, [("limit", "1")]])
def test_async_api_client_skips_none_or_sequence_timeout(params: Any) -> None:
    client = AsyncApiClient(host="http://localhost:6333")
    captured: dict[str, Any] = {}

    def fake_build_request(method: str, url: str, **kwargs: Any) -> MagicMock:
        captured.update(kwargs)
        return MagicMock()

    client._async_client.build_request = MagicMock(side_effect=fake_build_request)
    client.send = AsyncMock(return_value=None)

    asyncio.run(client.request(type_=None, method="GET", url="/collections", params=params))

    assert "timeout" not in captured
    assert captured["params"] == params
