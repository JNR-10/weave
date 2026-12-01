"""Stands in for serve_with_memory.py + mlx_lm.server in the runner tests (no MLX).

Same command line as the real launcher. It uses the real launcher's MarkBook and control port with
a fake mx, so the runner's mark requests go through the real protocol. A chat request whose text
says "b=<batch> p=<prefill>" sets the fake peak to batch * prefill * 1000 bytes, so a test can
tell which setting a memory mark belongs to.

FAKE_SERVER_MODE:
- ok;
- load_fails: the load fails, the process stays up and /health says 503, as in mlx_lm.server;
- die_on_eval: the process exits at the first evaluator request;
- hang: the b=2 p=1024 request never gets an answer;
- unhealthy_on_eval: from the first evaluator request on, /health says 503 and requests get 500,
  as when mlx_lm.server's generation thread dies (for example on an MLX allocation error).

FAKE_HANG_AT_REQUEST=N makes the Nth streamed request hang, whatever its text (for a manual run
of the real evaluator, whose prompts do not say "b=... p=...").
"""

import importlib.util
import json
import os
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location(
    "serve_with_memory", ROOT / "scripts/phase2/serve_with_memory.py"
)
launcher = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(launcher)

MODE = os.environ.get("FAKE_SERVER_MODE", "ok")
LOAD_PEAK = 4_000_000


class FakeMx:
    def __init__(self):
        self.peak = LOAD_PEAK

    def get_peak_memory(self):
        return self.peak

    def get_active_memory(self):
        return 1_000

    def get_cache_memory(self):
        return 0

    def reset_peak_memory(self):
        self.peak = 0


def main():
    split = sys.argv.index("--")
    marks_dir = Path(sys.argv[sys.argv.index("--marks-dir") + 1])
    server_args = sys.argv[split + 1 :]
    port = int(server_args[server_args.index("--port") + 1])
    mx = FakeMx()
    book = launcher.MarkBook(marks_dir, mx)
    state = {"healthy": True, "streamed": 0}
    hang_at = int(os.environ.get("FAKE_HANG_AT_REQUEST", "0"))

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def _reply(self, code, body):
            data = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _stream(self, body):
            """OpenAI-style server-sent events, as the real evaluator reads them."""
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.end_headers()
            words = ["Fake", " answer", " tokens."][: max(1, body.get("max_tokens") or 3)]
            for word in words:
                chunk = {"choices": [{"index": 0, "delta": {"content": word}}]}
                self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode())
                self.wfile.flush()
                time.sleep(0.01)
            done = {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}
            usage = {"choices": [], "usage": {"prompt_tokens": 1100, "completion_tokens": 3}}
            for event in (done, usage):
                self.wfile.write(f"data: {json.dumps(event)}\n\n".encode())
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()

        def do_GET(self):
            if self.path == "/health":
                ok = state["healthy"]
                self._reply(200 if ok else 503, {"status": "ok" if ok else "unavailable"})
            else:
                self._reply(404, {})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            text = body["messages"][-1]["content"]
            setting = re.search(r"b=(\d+) p=(\d+)", text)
            if setting:
                if MODE == "die_on_eval":
                    os._exit(9)
                mx.peak = max(mx.peak, int(setting[1]) * int(setting[2]) * 1000)
                if MODE == "hang" and setting[0] == "b=2 p=1024":
                    time.sleep(3600)
                if MODE == "unhealthy_on_eval":
                    state["healthy"] = False
            if not state["healthy"]:
                self._reply(500, {"error": "generation thread died"})
                return
            if body.get("stream"):
                state["streamed"] += 1
                if state["streamed"] == hang_at:
                    time.sleep(3600)
                self._stream(body)
                return
            self._reply(
                200,
                {
                    "choices": [{"message": {"role": "assistant", "content": "Hi."}}],
                    "usage": {"prompt_tokens": 12, "completion_tokens": 2},
                },
            )

    def load():
        time.sleep(0.2)
        if MODE == "load_fails":
            state["healthy"] = False
            book.record(0, "load_failed", error="RuntimeError('[metal::malloc] 16 GB')")
        else:
            book.record(0, "load")

    book.serve_requests()
    httpd = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    threading.Thread(target=load, daemon=True).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        httpd.server_close()


if __name__ == "__main__":
    main()
