"""The BETTER / WORSE / NO_FINDING decision rule (spec 0003, "Statistics and the decision rule").

The p95 ratio candidate/reference gets a two-level bootstrap interval. BETTER needs both cells
complete and past the validity and fidelity gates, no more failed or OOM requests than the
reference, and the whole interval below ``1 - margin``. WORSE is the same rule the other way round.
Anything else is NO_FINDING, with every unmet BETTER condition listed in plain words.
"""

import math
from dataclasses import dataclass
from enum import Enum

from weave.evaluation.bootstrap import Interval, bootstrap_ratio_interval


class Verdict(str, Enum):
    BETTER = "BETTER"
    WORSE = "WORSE"
    NO_FINDING = "NO_FINDING"


@dataclass(frozen=True)
class ArmEvidence:
    """One arm's cell: latency values per repeat, failures, and the gate results."""

    repeats: tuple[tuple[float, ...], ...]
    failures: int
    complete: bool
    passed_validity: bool
    passed_fidelity: bool

    def __post_init__(self) -> None:
        if (
            isinstance(self.failures, bool)
            or not isinstance(self.failures, int)
            or self.failures < 0
        ):
            raise ValueError(f"failures: expected an integer >= 0, got {self.failures!r}")
        # A failed or OOM request is inf in the repeats; the count BETTER compares must agree.
        held = sum(1 for repeat in self.repeats for v in repeat if v == math.inf)
        if held != self.failures:
            raise ValueError(
                f"failures: {self.failures} declared, but the repeats hold {held} failed or "
                "OOM requests (inf)"
            )


@dataclass(frozen=True)
class Decision:
    """The verdict, the ratio interval behind it, the margin used and the reasons."""

    verdict: Verdict
    ratio: Interval
    margin: float
    reasons: tuple[str, ...]


def _gate_reasons(candidate: ArmEvidence, reference: ArmEvidence) -> list[str]:
    reasons: list[str] = []
    for label, arm in (("candidate", candidate), ("reference", reference)):
        if not arm.complete:
            reasons.append(f"{label} cell incomplete")
        if not arm.passed_validity:
            reasons.append(f"{label} cell failed the validity gates")
        if not arm.passed_fidelity:
            reasons.append(f"{label} cell failed the fidelity gate")
    return reasons


def _fmt(x: float | None) -> str:
    return "undefined" if x is None else ("inf" if math.isinf(x) else f"{x:.2f}")


def _interval_text(interval: Interval) -> str:
    return f"[{_fmt(interval.low)}, {_fmt(interval.high)}]"


def decide(
    candidate: ArmEvidence,
    reference: ArmEvidence,
    *,
    margin: float,
    seed: int,
    q: float = 0.95,
    n_resamples: int = 10_000,
) -> Decision:
    """Decide whether the candidate is better, worse or not distinguishable from the reference."""
    if isinstance(margin, bool) or not isinstance(margin, (int, float)) or not 0.05 <= margin < 1:
        raise ValueError(f"margin: must satisfy 0.05 <= margin < 1, got {margin!r}")
    ratio = bootstrap_ratio_interval(
        candidate.repeats, reference.repeats, seed=seed, q=q, n_resamples=n_resamples
    )
    gates = _gate_reasons(candidate, reference)
    better_limit = 1 - margin
    worse_limit = 1 / (1 - margin)
    text = _interval_text(ratio)

    # Unmet BETTER conditions, in the order the spec lists them.
    better_reasons = list(gates)
    if candidate.failures > reference.failures:
        better_reasons.append(
            f"candidate has more failed or OOM requests ({candidate.failures}) "
            f"than the reference ({reference.failures})"
        )
    if not ratio.defined:
        better_reasons.append(
            "ratio interval is undefined (both arms' pooled p95 is a failed request)"
        )
    elif not ratio.high < better_limit:  # type: ignore[operator]
        better_reasons.append(f"ratio interval {text} does not lie wholly below {better_limit:.2f}")
    if not better_reasons:
        reason = f"ratio interval {text} lies wholly below {better_limit:.2f} (margin {margin:.0%})"
        return Decision(Verdict.BETTER, ratio, margin, (reason,))

    if (
        not gates
        and reference.failures <= candidate.failures
        and ratio.defined
        and ratio.low > worse_limit  # type: ignore[operator]
    ):
        reason = f"ratio interval {text} lies wholly above {worse_limit:.2f} (margin {margin:.0%})"
        return Decision(Verdict.WORSE, ratio, margin, (reason,))

    return Decision(Verdict.NO_FINDING, ratio, margin, tuple(better_reasons))
