from typing import Any

import pytest

from qdrant_client import AsyncQdrantClient, QdrantClient

CLIENTS = (QdrantClient, AsyncQdrantClient)


def _rest_uri(client_cls: type[QdrantClient] | type[AsyncQdrantClient], **kwargs: Any) -> str:
    client = client_cls(check_compatibility=False, **kwargs)
    return client._client.rest_uri


@pytest.mark.parametrize("client_cls", CLIENTS)
@pytest.mark.parametrize(
    "url",
    [
        "http://localhost:6333",
        "http://localhost:6333/",
        "http://localhost:6333//",
        "http://localhost:6333///",
        "https://gw.example.com/",
    ],
)
def test_slash_only_url_path_with_prefix(client_cls, url):
    expected_host = (
        "https://gw.example.com:6333" if url.startswith("https://") else "http://localhost:6333"
    )
    prefix = "qdrant" if "gw.example.com" in url else "v1"
    assert _rest_uri(client_cls, url=url, prefix=prefix) == f"{expected_host}/{prefix}"


@pytest.mark.parametrize("client_cls", CLIENTS)
@pytest.mark.parametrize("url", ["http://localhost:6333/v1", "http://localhost:6333/v1/"])
def test_url_path_prefix_conflict_reports_prefix_argument(client_cls, url):
    with pytest.raises(ValueError, match=r"prefix is v2") as exc_info:
        client_cls(url=url, prefix="v2", check_compatibility=False)
    message = str(exc_info.value)
    assert f"url is {url}" in message
    assert "prefix is /v1" not in message


@pytest.mark.parametrize("client_cls", CLIENTS)
@pytest.mark.parametrize(
    ("url", "prefix", "expected"),
    [
        ("http://localhost:6333", None, "http://localhost:6333"),
        ("http://localhost:6333", "v1", "http://localhost:6333/v1"),
        ("http://localhost:6333", "v1/", "http://localhost:6333/v1/"),
        ("http://localhost:6333/v1", None, "http://localhost:6333/v1"),
        ("http://localhost:6333/v1/", None, "http://localhost:6333/v1/"),
        ("http://localhost:6333/", None, "http://localhost:6333"),
        ("https://gw.example.com/", None, "https://gw.example.com:6333"),
    ],
)
def test_url_and_prefix_rest_uri(client_cls, url, prefix, expected):
    kwargs = {"url": url}
    if prefix is not None:
        kwargs["prefix"] = prefix
    assert _rest_uri(client_cls, **kwargs) == expected
