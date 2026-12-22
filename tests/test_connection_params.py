import pytest

from qdrant_client import AsyncQdrantClient, QdrantClient

SCHEMELESS_URLS = [
    ("qdrant:6333", "http://qdrant:6333"),
    ("qdrant:6333/api", "http://qdrant:6333/api"),
    ("my-service:6333", "http://my-service:6333"),
    ("localhost:6333", "http://localhost:6333"),
    ("qdrant.internal:6333", "http://qdrant.internal:6333"),
]

EXPLICIT_SCHEME_URLS = [
    ("http://qdrant:6333", "http://qdrant:6333"),
    ("https://qdrant:6333", "https://qdrant:6333"),
    ("http://localhost:6333", "http://localhost:6333"),
    ("https://qdrant.internal:6333", "https://qdrant.internal:6333"),
]


@pytest.mark.parametrize("url, expected", SCHEMELESS_URLS)
def test_qdrant_client_schemeless_host_port(url, expected):
    client = QdrantClient(url=url, check_compatibility=False)
    assert client._client.rest_uri == expected


@pytest.mark.parametrize("url, expected", SCHEMELESS_URLS)
def test_async_qdrant_client_schemeless_host_port(url, expected):
    client = AsyncQdrantClient(url=url, check_compatibility=False)
    assert client._client.rest_uri == expected


@pytest.mark.parametrize("url, expected", EXPLICIT_SCHEME_URLS)
def test_qdrant_client_explicit_http_https(url, expected):
    client = QdrantClient(url=url, check_compatibility=False)
    assert client._client.rest_uri == expected


@pytest.mark.parametrize("url, expected", EXPLICIT_SCHEME_URLS)
def test_async_qdrant_client_explicit_http_https(url, expected):
    client = AsyncQdrantClient(url=url, check_compatibility=False)
    assert client._client.rest_uri == expected


def test_qdrant_client_unknown_scheme_still_raises():
    with pytest.raises(ValueError, match="Unknown scheme: ftp"):
        QdrantClient(url="ftp://qdrant:6333", check_compatibility=False)


def test_async_qdrant_client_unknown_scheme_still_raises():
    with pytest.raises(ValueError, match="Unknown scheme: ftp"):
        AsyncQdrantClient(url="ftp://qdrant:6333", check_compatibility=False)
