"""The read client waits and tries again when the project is over its rate."""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from unfinished_machines.reader import ReadError, Reader


def serve(refusals):
    seen = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            seen.append(self.path)
            refused = len(seen) <= refusals
            body = json.dumps({"error": {"code": "rate_limited", "message": "slow down"}}
                              if refused else {"indicators": []}).encode()
            self.send_response(429 if refused else 200)
            if refused:
                self.send_header("Retry-After", "0.1")
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server, seen


def test_a_rate_limited_read_is_tried_again():
    server, seen = serve(refusals=2)
    try:
        reader = Reader(read_key="k", endpoint=f"http://127.0.0.1:{server.server_port}/v1")
        reader._get("indicators")
        assert len(seen) == 3
    finally:
        server.shutdown()


def test_it_gives_up_after_two_waits():
    server, seen = serve(refusals=10)
    try:
        reader = Reader(read_key="k", endpoint=f"http://127.0.0.1:{server.server_port}/v1")
        with pytest.raises(ReadError) as caught:
            reader._get("indicators")
        assert caught.value.status == 429 and len(seen) == 3
    finally:
        server.shutdown()
