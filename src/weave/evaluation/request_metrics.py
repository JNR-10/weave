"""Per-request latency metrics and failure accounting (spec 0003, "Metrics").

A failed or out-of-memory request counts as infinitely slow in every latency column, so it lands at
the top of every quantile. Token counts come from the tokenizer or the server, never from streamed
chunks; this module only checks that they are consistent.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass

STATUSES = ("success", "failed", "oom")
LATENCY_METRICS = ("ttft_ms", "e2e_ms", "tpot_ms")


@dataclass(frozen=True)
class RequestOutcome:
    """One measured request: its status and, for a success, its timings."""

    status: str
    ttft_ms: float | None = None
    e2e_ms: float | None = None
    output_tokens: int | None = None
    itl_ms: tuple[float, ...] = ()

    def __post_init__(self) -> None:
        if self.status not in STATUSES:
            raise ValueError(f"status: expected one of {STATUSES}, got {self.status!r}")
        if self.status != "success":
            for name in ("ttft_ms", "e2e_ms", "output_tokens"):
                value = getattr(self, name)
                if value is not None:
                    raise ValueError(f"{name}: must be None when status is {self.status!r}")
            if len(self.itl_ms) != 0:
                raise ValueError(f"itl_ms: must be empty when status is {self.status!r}")
            return
        ttft, e2e, tokens = self.ttft_ms, self.e2e_ms, self.output_tokens
        if not _is_finite_number(ttft) or ttft <= 0:
            raise ValueError(f"ttft_ms: expected a finite number > 0 for a success, got {ttft!r}")
        if not _is_finite_number(e2e) or e2e < ttft:
            raise ValueError(f"e2e_ms: expected a finite number >= ttft_ms, got {e2e!r}")
        if isinstance(tokens, bool) or not isinstance(tokens, int) or tokens < 1:
            raise ValueError(f"output_tokens: expected an integer >= 1, got {tokens!r}")
        for i, gap in enumerate(self.itl_ms):
            if not _is_finite_number(gap) or gap < 0:
                raise ValueError(f"itl_ms[{i}]: expected a finite number >= 0, got {gap!r}")


def _is_finite_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def tpot_ms(r: RequestOutcome) -> float | None:
    """Time per output token after the first; None for a 1-token success, inf for a failure."""
    if r.status != "success":
        return math.inf
    assert r.ttft_ms is not None and r.e2e_ms is not None and r.output_tokens is not None
    if r.output_tokens < 2:
        return None
    return (r.e2e_ms - r.ttft_ms) / (r.output_tokens - 1)


def latency_column(requests: Sequence[RequestOutcome], metric: str) -> list[float]:
    """One value per request (inf for failures); TPOT leaves out requests where it is undefined."""
    if metric not in LATENCY_METRICS:
        raise ValueError(f"metric: expected one of {LATENCY_METRICS}, got {metric!r}")
    column: list[float] = []
    for r in requests:
        if metric == "tpot_ms":
            value = tpot_ms(r)
            if value is None:
                continue
        elif r.status != "success":
            value = math.inf
        else:
            value = getattr(r, metric)
        column.append(value)
    return column


def itl_column(requests: Sequence[RequestOutcome]) -> list[float]:
    """Every inter-token latency of the successes, plus one inf per failed or OOM request."""
    column: list[float] = []
    for r in requests:
        if r.status == "success":
            column.extend(r.itl_ms)
        else:
            column.append(math.inf)
    return column


def failure_counts(requests: Sequence[RequestOutcome]) -> dict[str, int]:
    """Counts of failed and out-of-memory requests, and their total."""
    failed = sum(1 for r in requests if r.status == "failed")
    oom = sum(1 for r in requests if r.status == "oom")
    return {"failed": failed, "oom": oom, "total": failed + oom}
