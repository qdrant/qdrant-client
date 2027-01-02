import asyncio
from http.server import BaseHTTPRequestHandler, HTTPServer
from threading import Thread

from qdrant_client import AsyncQdrantClient, QdrantClient


def test_api_key_is_not_sent_to_another_host_on_redirect():
    received = []

    class RedirectToLocalhost(BaseHTTPRequestHandler):
        def do_GET(self):
            host = self.headers["Host"]
            received.append((host.split(":")[0], self.headers["api-key"]))
            body = b'{"result": {"collections": []}, "status": "ok", "time": 0}'
            if host.startswith("127.0.0.1"):
                body = b""
                self.send_response(307)
                self.send_header("Location", f"http://localhost:{server.server_port}{self.path}")
            else:
                self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    async def get_collections_async(**kwargs):
        client = AsyncQdrantClient(**kwargs)
        await client.get_collections()
        await client.close()

    with HTTPServer(("127.0.0.1", 0), RedirectToLocalhost) as server:
        Thread(target=server.serve_forever, daemon=True).start()
        kwargs = {
            "url": f"http://127.0.0.1:{server.server_port}",
            "api_key": "secret",
            "follow_redirects": True,
            "check_compatibility": False,
        }
        QdrantClient(**kwargs).get_collections()
        asyncio.run(get_collections_async(**kwargs))
        server.shutdown()

    assert received == [("127.0.0.1", "secret"), ("localhost", None)] * 2
