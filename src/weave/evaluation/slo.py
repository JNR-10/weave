"""SLO attainment and goodput (spec 0003, "SLOs and goodput").

MLPerf's server limits (TTFT <= 2 s, TPOT <= 100 ms for an 8B-class model) are only the plan's
starting point. The limits used here always come from the evaluation plan, declared per model.
A failed or out-of-memory request is a miss. A success with a single output token has no TPOT, so
it is judged on TTFT alone.
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass

from weave.evaluation.request_metrics import RequestOutcome, tpot_ms


@dataclass(frozen=True)
class SloLimits:
    """The TTFT and TPOT limits a request must both meet, in milliseconds."""

    ttft_ms: float
    tpot_ms: float

    def __post_init__(self) -> None:
        for name in ("ttft_ms", "tpot_ms"):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value <= 0
            ):
                raise ValueError(f"{name}: expected a finite number > 0, got {value!r}")


def _meets(r: RequestOutcome, limits: SloLimits) -> bool:
    if r.status != "success":
        return False
    assert r.ttft_ms is not None
    if r.ttft_ms > limits.ttft_ms:
        return False
    tpot = tpot_ms(r)
    return tpot is None or tpot <= limits.tpot_ms


def slo_attainment(requests: Sequence[RequestOutcome], limits: SloLimits) -> float:
    """Share of requests that are successes within both limits."""
    if len(requests) == 0:
        raise ValueError("requests: must not be empty")
    return sum(1 for r in requests if _meets(r, limits)) / len(requests)


def goodput_rps(requests: Sequence[RequestOutcome], limits: SloLimits, wall_ms: float) -> float:
    """Requests meeting the SLO per second of measured wall time."""
    if (
        isinstance(wall_ms, bool)
        or not isinstance(wall_ms, (int, float))
        or not math.isfinite(wall_ms)
        or wall_ms <= 0
    ):
        raise ValueError(f"wall_ms: expected a finite number > 0, got {wall_ms!r}")
    return sum(1 for r in requests if _meets(r, limits)) / (wall_ms / 1000)
