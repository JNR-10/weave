"""Start the stock mlx_lm.server unchanged, plus MLX memory marks (spec 0007).

    python serve_with_memory.py --marks-dir DIR -- <mlx_lm.server arguments>

The server code is not changed. Two things are added around it:

- when the model finishes loading, a "load" mark records MLX's peak memory for the load;
- on SIGUSR1, a mark named in DIR/request.json records the peak since the previous mark.

Every mark then resets MLX's peak, so each mark is the peak of one segment (load, warm-up, one
evaluator setting). Marks go to DIR/marks.jsonl, one JSON object per line. The peak is MLX's own
count, `mx.get_peak_memory`, the same number Phase 1 records. Imports MLX only inside main(), so
the file imports on Intel.
"""

import argparse
import functools
import json
import os
import platform
import signal
import sys
import threading
import time
from pathlib import Path

MARKS_FILE = "marks.jsonl"
REQUEST_FILE = "request.json"
DEVICE_FILE = "device.json"


class MarkBook:
    """Writes memory marks for one server process."""

    def __init__(self, marks_dir: Path, mx):
        self.path = Path(marks_dir) / MARKS_FILE
        self.request_path = Path(marks_dir) / REQUEST_FILE
        self.mx = mx
        self._lock = threading.Lock()

    def record(self, seq: int, label: str, **extra) -> dict:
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

    def on_signal(self, signum, frame) -> None:
        """SIGUSR1 handler: record the mark the runner asked for in request.json."""
        try:
            request = json.loads(self.request_path.read_text(encoding="utf-8"))
            self.record(int(request["seq"]), str(request["label"]))
        except Exception as error:  # a bad request must never take the server down
            self.record(-1, "unreadable_request", error=repr(error))


def watch_load(provider_cls, book: MarkBook) -> None:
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
        "device_info": {k: v for k, v in mx.device_info().items()},
        "mlx_version": getattr(mx, "__version__", None),
        "mlx_lm_version": _package_version("mlx-lm"),
        "python_version": platform.python_version(),
        "server_args": server_args,
    }
    (args.marks_dir / DEVICE_FILE).write_text(json.dumps(device, indent=2), encoding="utf-8")
    watch_load(server.ModelProvider, book)
    signal.signal(signal.SIGUSR1, book.on_signal)
    sys.argv = ["mlx_lm.server", *server_args]
    server.main()


if __name__ == "__main__":
    main()
