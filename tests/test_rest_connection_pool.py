import asyncio
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Event, Thread

import httpx
import pytest

from qdrant_client import AsyncQdrantClient, QdrantClient
from qdrant_client.http.exceptions import ResponseHandlingException


@pytest.fixture
def localhost_server():
    release_first = Event()
    first_started = Event()
    client_addresses = []

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self):
            self.rfile.read(int(self.headers["Content-Length"]))
            client_addresses.append(self.client_address)
            if not first_started.is_set():
                first_started.set()
                release_first.wait(timeout=10)
            body = b'{"result": {"count": 0}, "status": "ok", "time": 0}'
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            yield (
                {
                    "url": f"http://127.0.0.1:{server.server_port}",
                    "pool_size": 1,
                    "check_compatibility": False,
                    "trust_env": False,
                },
                first_started,
                release_first,
                client_addresses,
            )
        finally:
            release_first.set()
            server.shutdown()
            worker.join()


def test_localhost_rest_pool_size_sync(localhost_server):
    kwargs, first_started, release_first, client_addresses = localhost_server
    client = QdrantClient(**kwargs)
    try:
        with ThreadPoolExecutor(max_workers=1) as executor:
            first = executor.submit(client.count, "test", timeout=10)
            try:
                assert first_started.wait(timeout=5)
                with pytest.raises(ResponseHandlingException) as exc:
                    client.count("test", timeout=1)
                assert isinstance(exc.value.source, httpx.PoolTimeout)
            finally:
                release_first.set()
            first.result(timeout=5)
        client.count("test")
    finally:
        client.close()
    assert len(set(client_addresses)) == len(client_addresses) == 2


def test_localhost_rest_pool_size_async(localhost_server):
    kwargs, first_started, release_first, client_addresses = localhost_server

    async def run():
        client = AsyncQdrantClient(**kwargs)
        try:
            first = asyncio.create_task(client.count("test", timeout=10))
            try:
                assert await asyncio.to_thread(first_started.wait, 5)
                with pytest.raises(ResponseHandlingException) as exc:
                    await client.count("test", timeout=1)
                assert isinstance(exc.value.source, httpx.PoolTimeout)
            finally:
                release_first.set()
                await first
            await client.count("test")
        finally:
            await client.close()

    asyncio.run(run())
    assert len(set(client_addresses)) == len(client_addresses) == 2
