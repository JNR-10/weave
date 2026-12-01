"""Start the stock mlx_lm.server unchanged, plus MLX memory marks (spec 0007).

UNVERIFIED on Apple Silicon: tested only with a fake mx and a fake server (no MLX on Intel or CI).

    python serve_with_memory.py --marks-dir DIR -- <mlx_lm.server arguments>

The server code is not changed. Two things are added around it:

- when the model finishes loading, a "load" mark records MLX's peak memory for the load;
- a control port on 127.0.0.1 (its number in DIR/control.json) takes one JSON line,
  {"seq": n, "label": "..."}, records a mark with the peak since the previous mark, and answers
  with that mark. A thread waits on the port, so a mark is taken at once, however busy the
  server's own threads are.

Every mark then resets MLX's peak, so each mark is the peak of one segment (load, warm-up, one
evaluator setting). Marks go to DIR/marks.jsonl, one JSON object per line. The peak is MLX's own
count, `mx.get_peak_memory`, the same number Phase 1 records. MLX is imported only inside main(),
so the file imports on Intel.
"""

import argparse
import functools
import json
import os
import platform
import socket
import sys
import threading
import time
from pathlib import Path
from typing import Any

MARKS_FILE = "marks.jsonl"
CONTROL_FILE = "control.json"
DEVICE_FILE = "device.json"


def write_new(path: Path, data: Any) -> None:
    """Write once: a file that already exists is never overwritten."""
    with Path(path).open("x", encoding="utf-8") as f:
        f.write(json.dumps(data, indent=2) + "\n")


class MarkBook:
    """Writes memory marks for one server process. `mx` is mlx.core (or a test double)."""

    def __init__(self, marks_dir: Path, mx: Any):
        self.marks_dir = Path(marks_dir)
        self.path = self.marks_dir / MARKS_FILE
        self.mx = mx
        self._lock = threading.Lock()

    def record(self, seq: int, label: str, **extra: Any) -> dict:
        with self._lock:
            mark = {
                "seq": seq,
                "label": label,
                "wall_time_ns": time.time_ns(),
                "peak_bytes": int(self.mx.get_peak_memory()),
                "active_bytes": int(self.mx.get_active_memory()),
                "cache_bytes": int(self.mx.get_cache_memory()),
                **extra,
            }
            self.mx.reset_peak_memory()
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(mark) + "\n")
                f.flush()
                os.fsync(f.fileno())
        return mark

    def serve_requests(self) -> int:
        """Open the control port in a background thread; returns its number."""
        listener = socket.create_server(("127.0.0.1", 0))
        port = listener.getsockname()[1]

        def answer(conn: socket.socket) -> None:
            with conn, conn.makefile("rwb") as stream:
                try:
                    request = json.loads(stream.readline())
                    reply = self.record(int(request["seq"]), str(request["label"]))
                except Exception as error:  # a bad request must never take the server down
                    reply = {"error": repr(error)}
                stream.write((json.dumps(reply) + "\n").encode())
                stream.flush()

        def serve() -> None:
            while True:
                conn, _ = listener.accept()
                answer(conn)

        threading.Thread(target=serve, name="weave-memory-marks", daemon=True).start()
        write_new(self.marks_dir / CONTROL_FILE, {"port": port, "pid": os.getpid()})
        return port


def request_mark(marks_dir: Path, seq: int, label: str, wait_s: float = 15.0) -> dict | None:
    """Ask the server's launcher for a mark; None if no launcher answers."""
    try:
        port = json.loads((Path(marks_dir) / CONTROL_FILE).read_text(encoding="utf-8"))["port"]
        with socket.create_connection(("127.0.0.1", port), timeout=wait_s) as conn:
            conn.sendall((json.dumps({"seq": seq, "label": label}) + "\n").encode())
            reply = json.loads(conn.makefile("rb").readline())
    except (OSError, ValueError, KeyError):
        return None
    return None if "error" in reply else reply


def watch_load(provider_cls: type, book: MarkBook) -> None:
    """Record a "load" mark when the server's default model finishes loading."""
    original = provider_cls.load_default

    @functools.wraps(original)
    def load_default(self, *args, **kwargs):
        try:
            result = original(self, *args, **kwargs)
        except Exception as error:
            book.record(0, "load_failed", error=repr(error))
            raise
        book.record(0, "load")
        return result

    provider_cls.load_default = load_default


def read_marks(marks_dir: Path) -> list[dict]:
    path = Path(marks_dir) / MARKS_FILE
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def _package_version(name: str) -> str | None:
    import importlib.metadata

    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def main(argv: list[str] | None = None) -> None:
    argv = sys.argv[1:] if argv is None else argv
    if "--" not in argv:
        raise SystemExit("usage: serve_with_memory.py --marks-dir DIR -- <mlx_lm.server arguments>")
    split = argv.index("--")
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--marks-dir", required=True, type=Path)
    args = parser.parse_args(argv[:split])
    server_args = argv[split + 1 :]

    import mlx.core as mx
    import mlx_lm.server as server

    book = MarkBook(args.marks_dir, mx)
    device = {
        "device_info": dict(mx.device_info()),
        "mlx_version": getattr(mx, "__version__", None) or _package_version("mlx"),
        "mlx_lm_version": _package_version("mlx-lm"),
        "python_version": platform.python_version(),
        "server_args": server_args,
    }
    write_new(args.marks_dir / DEVICE_FILE, device)
    watch_load(server.ModelProvider, book)
    book.serve_requests()
    sys.argv = ["mlx_lm.server", *server_args]
    server.main()


if __name__ == "__main__":
    main()
