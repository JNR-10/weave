"""The first outcome of a rank wins, and a timeout exits only when it wrote the record."""

import threading

from weave.runtime.outcome import Outcome, timeout_handler


class Recorder:
    def __init__(self):
        self.writes: list[tuple[str, dict]] = []
        self.exits: list[int] = []

    def write(self, status: str, extra: dict) -> None:
        self.writes.append((status, extra))

    def exit(self, code: int) -> None:
        self.exits.append(code)


def test_the_first_outcome_wins_and_later_ones_are_dropped():
    seen = Recorder()
    outcome = Outcome(seen.write)
    assert outcome.finish("success", {"tokens": [1]}) is True
    assert outcome.finish("error", {"error": "late"}) is False
    assert seen.writes == [("success", {"tokens": [1]})]


def test_a_timeout_after_success_neither_writes_nor_exits():
    # Mohit's race: the timer fires while the main thread is writing success.
    seen = Recorder()
    outcome = Outcome(seen.write)
    on_timeout = timeout_handler(outcome, 900.0, exit_process=seen.exit)
    outcome.finish("success", {})
    on_timeout()
    assert [status for status, _ in seen.writes] == ["success"]
    assert seen.exits == []


def test_a_timeout_first_writes_the_error_and_exits_3():
    seen = Recorder()
    outcome = Outcome(seen.write)
    timeout_handler(outcome, 2.5, exit_process=seen.exit)()
    assert seen.writes == [
        ("error", {"error": {"type": "Timeout", "message": "no result in 2.5s"}})
    ]
    assert seen.exits == [3]
    assert outcome.finish("success", {}) is False


def test_exactly_one_writer_under_contention():
    seen = Recorder()
    outcome = Outcome(seen.write)
    start = threading.Barrier(8)
    won: list[bool] = []

    def race(i: int) -> None:
        start.wait()
        won.append(outcome.finish("success" if i % 2 else "error", {"i": i}))

    threads = [threading.Thread(target=race, args=(i,)) for i in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert won.count(True) == 1 and len(seen.writes) == 1
