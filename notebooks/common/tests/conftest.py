"""hello_gpu 单测共用的夹具。"""

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import importlib.util
import json
import threading

import pytest


def _import_triton_for_interpreter():
    """先开着 TRITON_INTERPRET 导入一次 Triton，再把环境变量还原。

    tl.sum 这些库函数能不能用解释器跑，在 import triton 那一刻就定了。PyTorch 会顺带 import triton：要是某个单测先触发了它、
    当时又没开解释器，后面在这个进程里用解释器的单测（Boss、试炼场 Boss）就全报 Cannot call @triton.jit'd……。
    真编译 Triton 的单测都在子进程里跑，并且去掉了这个环境变量，不受影响。
    """
    if importlib.util.find_spec("triton") is None:
        return
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("TRITON_INTERPRET", "1")
        importlib.import_module("triton.language")


_import_triton_for_interpreter()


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
