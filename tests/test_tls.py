import json
import ssl
import subprocess
import threading
import warnings
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Iterator

import numpy as np
import pytest

from qdrant_client import QdrantClient
from qdrant_client.common.version_check import get_server_version
from qdrant_client.http.exceptions import ResponseHandlingException


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args: object) -> None:
        pass

    def do_GET(self) -> None:
        self._respond({"result": {"collections": []}, "version": "1.0.0"})

    def do_PUT(self) -> None:
        self.rfile.read(int(self.headers["content-length"]))
        self._respond({"result": {"operation_id": 1, "status": "acknowledged"}})

    def _respond(self, body: dict) -> None:
        content = json.dumps({"status": "ok", "time": 0, **body}).encode()
        self.send_response(200)
        self.send_header("content-length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)


@pytest.fixture(scope="module")
def certificate(tmp_path_factory: pytest.TempPathFactory) -> tuple[str, str]:
    """A self-signed certificate, used by both the server and the client"""
    path: Path = tmp_path_factory.mktemp("tls")
    cert, key = str(path / "cert.pem"), str(path / "key.pem")
    subprocess.run(
        ["openssl", "req", "-x509", "-newkey", "rsa:2048", "-nodes", "-keyout", key, "-out", cert]
        + ["-days", "1", "-subj", "/CN=localhost", "-addext", "subjectAltName=DNS:localhost"],
        check=True,
        capture_output=True,
    )
    return cert, key


@pytest.fixture(scope="module")
def url(certificate: tuple[str, str]) -> Iterator[str]:
    """A server that requires a client certificate"""
    context = ssl.create_default_context(ssl.Purpose.CLIENT_AUTH, cafile=certificate[0])
    context.verify_mode = ssl.CERT_REQUIRED
    context.load_cert_chain(*certificate)
    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.socket = context.wrap_socket(
        server.socket, server_side=True, do_handshake_on_connect=False
    )
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"https://localhost:{server.server_port}"
    server.shutdown()


def test_certificate_paths(url: str, certificate: tuple[str, str]) -> None:
    options = {"verify": certificate[0], "cert": certificate}
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # httpx2 deprecates both options
        client = QdrantClient(url=url, check_compatibility=False, **options)
        assert client.get_collections().collections == []
        assert get_server_version(url, {}, None, 5, **options) == "1.0.0"

    # the paths reach the upload workers, which create their own REST clients
    client.upload_collection("test", vectors=np.ones((4, 2)), batch_size=2, parallel=2)


def test_certificates_are_verified(url: str, certificate: tuple[str, str]) -> None:
    for options in ({"cert": certificate}, {"verify": certificate[0]}):
        client = QdrantClient(url=url, check_compatibility=False, **options)
        with pytest.raises(ResponseHandlingException):
            client.get_collections()
