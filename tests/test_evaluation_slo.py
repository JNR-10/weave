"""Step 3c of spec 0003: SLO attainment and goodput, with made-up simulated numbers."""

import pytest

from weave.evaluation.request_metrics import RequestOutcome
from weave.evaluation.slo import SloLimits, goodput_rps, slo_attainment

LIMITS = SloLimits(ttft_ms=2000.0, tpot_ms=100.0)


def ok(ttft: float, e2e: float, tokens: int) -> RequestOutcome:
    return RequestOutcome("success", ttft_ms=ttft, e2e_ms=e2e, output_tokens=tokens)


def test_boundary_equality_counts_as_met():
    # TTFT exactly 2000; TPOT (2000 + 100 * 10 - 2000) / 10 = 100 exactly.
    at_limit = ok(2000.0, 3000.0, 11)
    assert slo_attainment([at_limit], LIMITS) == 1.0


def test_just_over_either_limit_misses():
    slow_first = ok(2000.5, 2500.0, 11)  # TTFT over
    slow_decode = ok(500.0, 1510.0, 11)  # TPOT (1510 - 500) / 10 = 101
    assert slo_attainment([slow_first, slow_decode], LIMITS) == 0.0


def test_failures_count_as_misses():
    requests = [ok(300.0, 1300.0, 11), RequestOutcome("failed"), RequestOutcome("oom")]
    # 1 of 3 meets the SLO.
    assert slo_attainment(requests, LIMITS) == pytest.approx(1 / 3)


def test_one_token_success_is_judged_on_ttft_only():
    # No TPOT exists; TTFT 1500 <= 2000 so it meets, TTFT 2500 does not.
    assert slo_attainment([ok(1500.0, 1500.0, 1)], LIMITS) == 1.0
    assert slo_attainment([ok(2500.0, 2500.0, 1)], LIMITS) == 0.0


def test_attainment_is_a_share():
    requests = [ok(300.0, 1300.0, 11)] * 3 + [ok(3000.0, 4000.0, 11)]
    assert slo_attainment(requests, LIMITS) == 0.75


def test_goodput_is_met_requests_per_second():
    # 3 of 4 meet the SLO over 6000 ms = 6 s: 3 / 6 = 0.5 requests/s.
    requests = [ok(300.0, 1300.0, 11)] * 3 + [RequestOutcome("oom")]
    assert goodput_rps(requests, LIMITS, 6000.0) == 0.5


def test_empty_requests_are_refused():
    with pytest.raises(ValueError, match="^requests"):
        slo_attainment([], LIMITS)


@pytest.mark.parametrize("wall_ms", [0, -5.0, float("inf"), float("nan")])
def test_goodput_refuses_bad_wall_time(wall_ms):
    with pytest.raises(ValueError, match="^wall_ms"):
        goodput_rps([ok(300.0, 1300.0, 11)], LIMITS, wall_ms)


@pytest.mark.parametrize(
    "ttft, tpot, field",
    [
        (0, 100.0, "ttft_ms"),
        (-1.0, 100.0, "ttft_ms"),
        (2000.0, 0, "tpot_ms"),
        (2000.0, -3.0, "tpot_ms"),
    ],
)
def test_invalid_limits_name_the_field(ttft, tpot, field):
    with pytest.raises(ValueError, match=f"^{field}"):
        SloLimits(ttft_ms=ttft, tpot_ms=tpot)
