"""hello_gpu 单测共用的夹具。"""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading

import pytest


@pytest.fixture
def fake_llm():
    """本机起一个假的 OpenAI 兼容接口：replies 里排好要回的 (状态码, JSON)，seen 记下每次请求的路径、Authorization 和正文。"""
    replies, seen = [], []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append({"path": self.path, "auth": self.headers.get("Authorization"), "body": body})
            status, payload = replies.pop(0)
            data = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield f"http://127.0.0.1:{server.server_address[1]}/v1", replies, seen
    server.shutdown()
    server.server_close()
