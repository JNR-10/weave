"""One outcome per rank: the first of success, error or timeout is written, later ones are dropped.

The timeout runs on a timer thread while the main thread may be finishing. A timeout must exit
the process only when it actually wrote the error record; if the main thread already wrote
success, exiting with an error code would contradict the record on disk.
"""

import os
import threading
from collections.abc import Callable
from typing import Any

TIMEOUT_EXIT_CODE = 3


class Outcome:
    """Calls ``write(status, extra)`` for the first outcome only."""

    def __init__(self, write: Callable[[str, dict[str, Any]], None]) -> None:
        self._write = write
        self._lock = threading.Lock()
        self._done = False

    def finish(self, status: str, extra: dict[str, Any]) -> bool:
        """Write this outcome if none was written yet; return whether this call wrote it."""
        with self._lock:
            if self._done:
                return False
            self._done = True
            self._write(status, extra)
            return True


def timeout_handler(
    outcome: Outcome,
    timeout_s: float,
    exit_process: Callable[[int], Any] = os._exit,
) -> Callable[[], None]:
    """Return the timer callback: write a timeout error and exit, unless an outcome came first.

    ``os._exit`` is the default because a peer stuck in a collective never returns, so the
    process cannot wait for the main thread.
    """

    def on_timeout() -> None:
        error = {"type": "Timeout", "message": f"no result in {timeout_s}s"}
        if outcome.finish("error", {"error": error}):
            exit_process(TIMEOUT_EXIT_CODE)

    return on_timeout
