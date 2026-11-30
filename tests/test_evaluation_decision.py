"""Step 3e of spec 0003: the BETTER / WORSE / NO_FINDING decision rule.

Latencies are deterministic made-up numbers. Resamples are about 500 to keep the tests fast.
"""

import dataclasses
import math

import pytest

from weave.evaluation.decision import ArmEvidence, Decision, Verdict, decide

N = 500
MARGIN = 0.05


def values(base: float, spread: int = 40) -> tuple[tuple[float, ...], ...]:
    # 5 repeats x 20 requests, each in [base, base + spread - 1].
    return tuple(tuple(base + ((i * 7 + r * 3) % spread) for i in range(20)) for r in range(5))


def arm(repeats, failures: int = 0, **gates) -> ArmEvidence:
    flags = {"complete": True, "passed_validity": True, "passed_fidelity": True} | gates
    return ArmEvidence(repeats=repeats, failures=failures, **flags)


REFERENCE = arm(values(1000.0))


def test_lower_latency_with_a_failure_per_repeat_is_not_better():
    # One inf per repeat: 5 of 100 values. The 95th of 100 is still finite, so the latency ratio
    # alone (about 0.8) would look better. The failure count must stop it.
    with_failure = tuple(rep[:-1] + (math.inf,) for rep in values(800.0))
    candidate = arm(with_failure, failures=5)
    decision = decide(candidate, REFERENCE, margin=MARGIN, seed=1, n_resamples=N)
    assert decision.verdict is Verdict.NO_FINDING
    assert any("failed or OOM" in r and "(5)" in r and "(0)" in r for r in decision.reasons)


def test_clearly_faster_candidate_is_better():
    decision = decide(arm(values(800.0)), REFERENCE, margin=MARGIN, seed=1, n_resamples=N)
    assert decision.verdict is Verdict.BETTER
    assert decision.ratio.high < 0.95
    assert len(decision.reasons) == 1
    assert "below 0.95" in decision.reasons[0]


def test_clearly_slower_candidate_is_worse():
    decision = decide(arm(values(1300.0)), REFERENCE, margin=MARGIN, seed=1, n_resamples=N)
    assert decision.verdict is Verdict.WORSE
    assert decision.ratio.low > 1 / 0.95
    assert "above" in decision.reasons[0]


def test_overlapping_noisy_arms_are_no_finding():
    # Candidate and reference come from the same spread of values, so the interval straddles 1.
    candidate = arm(values(1000.0))
    decision = decide(candidate, REFERENCE, margin=MARGIN, seed=1, n_resamples=N)
    assert decision.verdict is Verdict.NO_FINDING
    assert any("does not lie wholly below 0.95" in r for r in decision.reasons)


def test_a_difference_inside_the_margin_is_no_finding():
    # About 2% faster: below 1 but not below 1 - 0.05.
    decision = decide(arm(values(980.0)), REFERENCE, margin=MARGIN, seed=1, n_resamples=N)
    assert decision.verdict is Verdict.NO_FINDING


def test_a_larger_margin_demands_a_larger_gain():
    # Ratio is at most 839 / 1000, so BETTER at margin 0.05 but not at 0.30.
    candidate = arm(values(800.0))
    assert (
        decide(candidate, REFERENCE, margin=0.05, seed=1, n_resamples=N).verdict is Verdict.BETTER
    )
    wide = decide(candidate, REFERENCE, margin=0.30, seed=1, n_resamples=N)
    assert wide.verdict is Verdict.NO_FINDING


@pytest.mark.parametrize(
    "side, change, text",
    [
        ("candidate", {"complete": False}, "candidate cell incomplete"),
        ("reference", {"complete": False}, "reference cell incomplete"),
        ("candidate", {"passed_fidelity": False}, "candidate cell failed the fidelity gate"),
        ("reference", {"passed_validity": False}, "reference cell failed the validity gates"),
    ],
)
def test_unmet_gates_give_no_finding_with_the_matching_reason(side, change, text):
    candidate = arm(values(800.0), **(change if side == "candidate" else {}))
    reference = arm(values(1000.0), **(change if side == "reference" else {}))
    decision = decide(candidate, reference, margin=MARGIN, seed=1, n_resamples=N)
    assert decision.verdict is Verdict.NO_FINDING
    assert text in decision.reasons


def test_a_slower_candidate_is_not_worse_when_a_gate_fails():
    candidate = arm(values(1300.0), complete=False)
    decision = decide(candidate, REFERENCE, margin=MARGIN, seed=1, n_resamples=N)
    assert decision.verdict is Verdict.NO_FINDING


def test_a_slower_candidate_with_fewer_failures_is_not_worse():
    # WORSE needs the reference to have no more failures than the candidate.
    with_three = tuple(
        rep[:-1] + (math.inf,) if r < 3 else rep for r, rep in enumerate(values(1000.0))
    )
    reference = arm(with_three, failures=3)
    decision = decide(arm(values(1300.0)), reference, margin=MARGIN, seed=1, n_resamples=N)
    assert decision.verdict is Verdict.NO_FINDING


def test_both_arms_failing_everywhere_is_no_finding_with_an_undefined_interval():
    failing = arm(tuple((math.inf,) * 20 for _ in range(5)), failures=100)
    decision = decide(failing, failing, margin=MARGIN, seed=1, n_resamples=50)
    assert decision.verdict is Verdict.NO_FINDING
    assert not decision.ratio.defined
    assert any("undefined" in r for r in decision.reasons)


def test_same_seed_gives_an_identical_decision():
    candidate = arm(values(900.0))
    first = decide(candidate, REFERENCE, margin=MARGIN, seed=21, n_resamples=N)
    second = decide(candidate, REFERENCE, margin=MARGIN, seed=21, n_resamples=N)
    assert isinstance(first, Decision)
    assert first == second


def test_decision_records_the_margin():
    decision = decide(arm(values(800.0)), REFERENCE, margin=0.10, seed=1, n_resamples=N)
    assert decision.margin == 0.10


@pytest.mark.parametrize("margin", [0.04, 0.0, -0.1, 1.0, 1.5])
def test_margin_below_five_percent_or_at_one_is_refused(margin):
    with pytest.raises(ValueError, match="^margin"):
        decide(REFERENCE, REFERENCE, margin=margin, seed=1, n_resamples=10)


def test_invalid_failure_count_is_refused():
    with pytest.raises(ValueError, match="^failures"):
        dataclasses.replace(REFERENCE, failures=-1)


def test_failures_must_match_the_failed_requests_in_the_repeats():
    # Review of PR #5: an arm could declare 0 failures while carrying inf latencies, which
    # would slip past BETTER condition 2.
    with_two = tuple(
        rep[:-1] + (math.inf,) if r < 2 else rep for r, rep in enumerate(values(500.0))
    )
    assert arm(with_two, failures=2).failures == 2
    with pytest.raises(ValueError, match="failures: 0 declared, but the repeats hold 2"):
        arm(with_two, failures=0)
    with pytest.raises(ValueError, match="failures: 3 declared, but the repeats hold 2"):
        arm(with_two, failures=3)


def test_a_faster_arm_with_one_failure_in_both_arms_is_better():
    # Same case as the bootstrap tie test: before the fix, one both-failed resample made the
    # interval undefined and the verdict NO_FINDING.
    def one_failure(base: float) -> tuple[tuple[float, ...], ...]:
        return tuple(
            rep[:-1] + (math.inf,) if r == 0 else rep for r, rep in enumerate(values(base))
        )

    decision = decide(
        arm(one_failure(500.0), 1),
        arm(one_failure(1000.0), 1),
        margin=MARGIN,
        seed=30,
        n_resamples=N,
    )
    assert decision.verdict is Verdict.BETTER
    assert decision.ratio.defined
