"""Two-level bootstrap intervals for a latency quantile and for a ratio of quantiles (spec 0003).

Resampling repeats first and then requests within each chosen repeat respects that requests in one
repeat share a server start and a thermal state. Every interval takes a required integer seed and
draws from one ``random.Random`` in a fixed call order, so the same inputs and seed always give the
same interval. Failed requests are ``math.inf`` and may therefore appear in an interval's ends.

In the ratio interval, a resample where both arms' quantiles are infinite (both fail at that
quantile) counts as a tie, ratio 1. Only when the pooled quantiles of both arms are infinite is the
ratio undefined.
"""

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass

from weave.evaluation.quantiles import nearest_rank


@dataclass(frozen=True)
class Interval:
    """A point estimate with a confidence interval; all three are None when undefined."""

    point: float | None
    low: float | None
    high: float | None
    confidence: float

    @property
    def defined(self) -> bool:
        return self.point is not None and self.low is not None and self.high is not None


def _check_repeats(repeats: Sequence[Sequence[float]], name: str = "repeats") -> None:
    if len(repeats) == 0:
        raise ValueError(f"{name}: need at least 1 repeat")
    for i, repeat in enumerate(repeats):
        if len(repeat) == 0:
            raise ValueError(f"{name}[{i}]: must not be empty")
        for j, v in enumerate(repeat):
            if isinstance(v, bool) or not isinstance(v, (int, float)) or math.isnan(v) or v < 0:
                raise ValueError(
                    f"{name}[{i}][{j}]: expected a number >= 0 (inf allowed), got {v!r}"
                )


def _check_settings(seed: int, n_resamples: int, confidence: float) -> None:
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError(f"seed: expected an integer, got {seed!r}")
    if isinstance(n_resamples, bool) or not isinstance(n_resamples, int) or n_resamples < 1:
        raise ValueError(f"n_resamples: expected an integer >= 1, got {n_resamples!r}")
    if (
        isinstance(confidence, bool)
        or not isinstance(confidence, (int, float))
        or not 0 < confidence < 1
    ):
        raise ValueError(f"confidence: must be in (0, 1), got {confidence!r}")


def _pooled(repeats: Sequence[Sequence[float]]) -> list[float]:
    return [v for repeat in repeats for v in repeat]


def two_level_resample(repeats: Sequence[Sequence[float]], rng: random.Random) -> list[float]:
    """Draw repeats with replacement, then each repeat's values with replacement, and pool."""
    _check_repeats(repeats)
    return _resample(repeats, rng)


def _resample(repeats: Sequence[Sequence[float]], rng: random.Random) -> list[float]:
    pooled: list[float] = []
    for repeat in rng.choices(repeats, k=len(repeats)):
        pooled.extend(rng.choices(repeat, k=len(repeat)))
    return pooled


def _ends(distribution: list[float], confidence: float) -> tuple[float, float]:
    ordered = sorted(distribution)
    alpha = 1 - confidence
    return nearest_rank(ordered, alpha / 2), nearest_rank(ordered, 1 - alpha / 2)


def bootstrap_quantile_interval(
    repeats: Sequence[Sequence[float]],
    *,
    seed: int,
    q: float = 0.95,
    n_resamples: int = 10_000,
    confidence: float = 0.95,
) -> Interval:
    """Percentile interval of the nearest-rank q-quantile over two-level resamples."""
    _check_repeats(repeats)
    _check_settings(seed, n_resamples, confidence)
    point = nearest_rank(_pooled(repeats), q)
    rng = random.Random(seed)
    distribution = [nearest_rank(_resample(repeats, rng), q) for _ in range(n_resamples)]
    low, high = _ends(distribution, confidence)
    return Interval(point, low, high, confidence)


def quantile_ratio(c: float, r: float) -> float | None:
    """Candidate quantile over reference quantile; inf is a failure, inf/inf is undefined."""
    for name, v in (("c", c), ("r", r)):
        if isinstance(v, bool) or not isinstance(v, (int, float)) or math.isnan(v) or v < 0:
            raise ValueError(f"{name}: expected a number >= 0 (inf allowed), got {v!r}")
    if r == 0:
        raise ValueError("r: the reference quantile must not be 0")
    if math.isinf(c) and math.isinf(r):
        return None
    if math.isinf(c):
        return math.inf
    if math.isinf(r):
        return 0.0
    return c / r


def bootstrap_ratio_interval(
    candidate_repeats: Sequence[Sequence[float]],
    reference_repeats: Sequence[Sequence[float]],
    *,
    seed: int,
    q: float = 0.95,
    n_resamples: int = 10_000,
    confidence: float = 0.95,
) -> Interval:
    """Interval of quantile(candidate) / quantile(reference); undefined if the pooled ratio is.

    A resample where both quantiles are infinite counts as a tie (1.0): one such draw among
    thousands must not discard the interval when the pooled quantiles are finite.
    """
    _check_repeats(candidate_repeats, "candidate_repeats")
    _check_repeats(reference_repeats, "reference_repeats")
    _check_settings(seed, n_resamples, confidence)
    point = quantile_ratio(
        nearest_rank(_pooled(candidate_repeats), q), nearest_rank(_pooled(reference_repeats), q)
    )
    undefined = Interval(None, None, None, confidence)
    if point is None:
        return undefined
    rng = random.Random(seed)
    ratios: list[float] = []
    for _ in range(n_resamples):
        # Fixed call order: the candidate is resampled first, then the reference.
        c = nearest_rank(_resample(candidate_repeats, rng), q)
        r = nearest_rank(_resample(reference_repeats, rng), q)
        ratio = quantile_ratio(c, r)
        ratios.append(1.0 if ratio is None else ratio)
    low, high = _ends(ratios, confidence)
    return Interval(point, low, high, confidence)
