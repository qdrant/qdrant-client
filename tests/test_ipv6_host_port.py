from unittest.mock import MagicMock, patch

import pytest

from qdrant_client.async_qdrant_remote import AsyncQdrantRemote
from qdrant_client.connection import format_host_port, get_async_channel, get_channel
from qdrant_client.qdrant_remote import QdrantRemote


@pytest.mark.parametrize(
    ("host", "port", "expected"),
    [
        ("fd00::1", 6333, "[fd00::1]:6333"),
        ("[fd00::1]", 6333, "[fd00::1]:6333"),
        ("fd00::1", None, "[fd00::1]"),
        ("[fd00::1]", None, "[fd00::1]"),
        ("127.0.0.1", 6333, "127.0.0.1:6333"),
        ("localhost", None, "localhost"),
    ],
)
def test_format_host_port(host: str, port: int | None, expected: str) -> None:
    assert format_host_port(host, port) == expected


def test_qdrant_remote_ipv6_url_and_host() -> None:
    remote_from_url = QdrantRemote(url="http://[fd00::1]:6333", check_compatibility=False)
    assert remote_from_url.rest_uri == "http://[fd00::1]:6333"

    remote_from_bare_url = QdrantRemote(url="fd00::1", check_compatibility=False)
    assert remote_from_bare_url.rest_uri == "http://[fd00::1]:6333"

    remote_from_host = QdrantRemote(host="fd00::1", check_compatibility=False)
    assert remote_from_host.rest_uri == "http://[fd00::1]:6333"

    with patch("qdrant_client.connection.grpc.insecure_channel", return_value=MagicMock()) as mock_ch:
        get_channel(host="fd00::1", port=6334, ssl=False)
        assert mock_ch.call_args.args[0] == "[fd00::1]:6334"


def test_async_qdrant_remote_ipv6_url_and_host() -> None:
    remote_from_url = AsyncQdrantRemote(url="http://[fd00::1]:6333", check_compatibility=False)
    assert remote_from_url.rest_uri == "http://[fd00::1]:6333"

    remote_from_bare_url = AsyncQdrantRemote(url="fd00::1", check_compatibility=False)
    assert remote_from_bare_url.rest_uri == "http://[fd00::1]:6333"

    remote_from_host = AsyncQdrantRemote(host="fd00::1", check_compatibility=False)
    assert remote_from_host.rest_uri == "http://[fd00::1]:6333"

    with patch("qdrant_client.connection.grpc.aio.insecure_channel", return_value=MagicMock()) as mock_ch:
        get_async_channel(host="fd00::1", port=6334, ssl=False)
        assert mock_ch.call_args.args[0] == "[fd00::1]:6334"
