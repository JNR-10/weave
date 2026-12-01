"""The memory launcher for stock mlx_lm.server (spec 0007), with a fake mlx.core.

The fake copies MLX's documented counters: reset_peak_memory sets the peak to zero. These tests
prove what is recorded and when, not the real MLX numbers.
"""

import importlib.util
import json
import socket
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "serve_with_memory", ROOT / "scripts/phase2/serve_with_memory.py"
)
launcher = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(launcher)


class FakeMx:
    def __init__(self, peak=5_000, active=3_000, cache=1_000):
        self.peak, self.active, self.cache = peak, active, cache

    def get_peak_memory(self):
        return self.peak

    def get_active_memory(self):
        return self.active

    def get_cache_memory(self):
        return self.cache

    def reset_peak_memory(self):
        self.peak = 0


def test_a_mark_records_the_segment_peak_then_starts_a_new_segment(tmp_path):
    mx = FakeMx()
    book = launcher.MarkBook(tmp_path, mx)
    book.record(seq=1, label="warmup")
    mx.peak = 7_000
    book.record(seq=2, label="b1-p1024-same")
    marks = launcher.read_marks(tmp_path)
    assert [(m["seq"], m["label"], m["peak_bytes"]) for m in marks] == [
        (1, "warmup", 5_000),
        (2, "b1-p1024-same", 7_000),
    ]
    assert marks[0]["active_bytes"] == 3_000 and marks[0]["cache_bytes"] == 1_000
    # After the second mark the peak was reset, so a third mark with no new work reads zero.
    book.record(seq=3, label="idle")
    assert launcher.read_marks(tmp_path)[-1]["peak_bytes"] == 0


def test_a_mark_asked_for_over_the_control_port_is_recorded_and_returned(tmp_path):
    book = launcher.MarkBook(tmp_path, FakeMx())
    book.serve_requests()
    mark = launcher.request_mark(tmp_path, seq=4, label="b2-p4096-different")
    assert (mark["seq"], mark["label"], mark["peak_bytes"]) == (4, "b2-p4096-different", 5_000)
    assert launcher.read_marks(tmp_path) == [mark]


def test_a_garbled_request_is_answered_without_resetting_the_peak(tmp_path):
    mx = FakeMx()
    book = launcher.MarkBook(tmp_path, mx)
    port = book.serve_requests()
    with socket.create_connection(("127.0.0.1", port), timeout=5) as conn:
        conn.sendall(b"not json\n")
        reply = json.loads(conn.makefile("rb").readline())
    assert "error" in reply
    assert mx.peak == 5_000
    assert launcher.read_marks(tmp_path) == []


def test_no_mark_when_no_server_is_listening(tmp_path):
    assert launcher.request_mark(tmp_path, seq=1, label="warmup", wait_s=0.5) is None


class FakeProvider:
    def __init__(self, fail=False):
        self.fail = fail
        self.loaded = False

    def load_default(self):
        if self.fail:
            raise RuntimeError("[metal::malloc] Attempting to allocate 16 GB")
        self.loaded = True


def test_finishing_the_model_load_records_the_load_mark(tmp_path):
    book = launcher.MarkBook(tmp_path, FakeMx(peak=9_000))
    launcher.watch_load(FakeProvider, book)
    provider = FakeProvider()
    provider.load_default()
    assert provider.loaded
    [mark] = launcher.read_marks(tmp_path)
    assert (mark["seq"], mark["label"], mark["peak_bytes"]) == (0, "load", 9_000)


def test_a_failed_load_is_recorded_and_still_raised(tmp_path):
    book = launcher.MarkBook(tmp_path, FakeMx())
    launcher.watch_load(FakeProvider, book)
    with pytest.raises(RuntimeError, match="malloc"):
        FakeProvider(fail=True).load_default()
    [mark] = launcher.read_marks(tmp_path)
    assert mark["label"] == "load_failed"
    assert "malloc" in mark["error"]


def test_main_starts_the_stock_server_with_its_arguments_unchanged(tmp_path, monkeypatch):
    seen = {}
    fake_server = types.ModuleType("mlx_lm.server")
    fake_server.ModelProvider = FakeProvider

    def fake_main():
        seen["argv"] = list(sys.argv)
        FakeProvider().load_default()

    fake_server.main = fake_main
    fake_mlx_core = types.ModuleType("mlx.core")
    fake = FakeMx(peak=2_000)
    for name in ("get_peak_memory", "get_active_memory", "get_cache_memory", "reset_peak_memory"):
        setattr(fake_mlx_core, name, getattr(fake, name))
    fake_mlx_core.device_info = lambda: {"memory_size": 17_179_869_184}
    fake_mlx_core.__version__ = "0.32.4"
    monkeypatch.setitem(sys.modules, "mlx", types.ModuleType("mlx"))
    monkeypatch.setitem(sys.modules, "mlx.core", fake_mlx_core)
    monkeypatch.setitem(sys.modules, "mlx_lm", types.ModuleType("mlx_lm"))
    monkeypatch.setitem(sys.modules, "mlx_lm.server", fake_server)

    server_args = ["--model", "mlx-community/Qwen3.5-9B-MLX-4bit", "--port", "8080"]
    launcher.main(["--marks-dir", str(tmp_path), "--", *server_args])

    assert seen["argv"][1:] == server_args
    assert launcher.read_marks(tmp_path)[0]["label"] == "load"
    device = json.loads((tmp_path / "device.json").read_text())
    assert device["device_info"]["memory_size"] == 17_179_869_184
    assert device["mlx_version"] == "0.32.4"
    # The control port is open for the runner's mark requests.
    assert launcher.request_mark(tmp_path, seq=1, label="warmup")["peak_bytes"] == 0
