"""Nearest-rank quantiles for latency columns (spec 0003, "Quantiles").

The quantile is ``sorted(values)[ceil(q * n) - 1]``: it always returns an observed value and needs
no interpolation choice. A failed or out-of-memory request is recorded as ``math.inf`` so it sorts
last, and a policy cannot look fast by failing.
"""

import math
from collections.abc import Sequence
from typing import Any


def _check_q(q: Any) -> None:
    if isinstance(q, bool) or not isinstance(q, (int, float)) or math.isnan(q):
        raise ValueError(f"q: expected a real number in (0, 1], got {q!r}")
    if not 0 < q <= 1:
        raise ValueError(f"q: must be in (0, 1], got {q!r}")


def _check_values(values: Sequence[float]) -> None:
    if len(values) == 0:
        raise ValueError("values: must not be empty")
    for i, v in enumerate(values):
        if isinstance(v, bool) or not isinstance(v, (int, float)) or math.isnan(v) or v < 0:
            raise ValueError(f"values[{i}]: expected a number >= 0 (inf allowed), got {v!r}")


def nearest_rank(values: Sequence[float], q: float) -> float:
    """Return ``sorted(values)[ceil(q * n) - 1]``; ``math.inf`` stands for a failed request."""
    _check_q(q)
    _check_values(values)
    n = len(values)
    # round() removes float error such as 0.29 * 100 == 28.999999999999996 before the ceiling.
    rank = math.ceil(round(q * n, 9))
    return sorted(values)[rank - 1]


def latency_summary(values: Sequence[float], *, min_n_for_p99: int = 100) -> dict[str, Any]:
    """Return n, p50, p90, p95 and p99; p99 is None when fewer than ``min_n_for_p99`` values."""
    n = len(values)
    return {
        "n": n,
        "p50": nearest_rank(values, 0.50),
        "p90": nearest_rank(values, 0.90),
        "p95": nearest_rank(values, 0.95),
        "p99": nearest_rank(values, 0.99) if n >= min_n_for_p99 else None,
    }
