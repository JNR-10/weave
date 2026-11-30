"""Step 3a of spec 0003: nearest-rank quantiles and the latency summary.

Known answers are worked by hand in the comments. Failed requests are math.inf and sort last.
"""

import math

import pytest

from weave.evaluation.quantiles import latency_summary, nearest_rank

ONE_TO_TWENTY = [float(i) for i in range(1, 21)]


def test_p95_of_twenty_values_is_the_nineteenth():
    # ceil(0.95 * 20) = ceil(19.0) = 19, so the 19th smallest value, 19.
    assert nearest_rank(ONE_TO_TWENTY, 0.95) == 19.0


def test_p50_of_twenty_values_is_the_tenth():
    # ceil(0.5 * 20) = 10.
    assert nearest_rank(ONE_TO_TWENTY, 0.5) == 10.0


def test_order_of_input_does_not_matter():
    assert nearest_rank(list(reversed(ONE_TO_TWENTY)), 0.95) == 19.0


def test_q_of_one_is_the_maximum():
    assert nearest_rank([3.0, 9.0, 1.0], 1.0) == 9.0


def test_rank_survives_float_error():
    # 0.29 * 100 is 28.999999999999996 in floating point and 0.57 * 100 is 56.99999999999999;
    # rounding first gives the exact ranks 29 and 57.
    values = [float(i) for i in range(1, 101)]
    assert nearest_rank(values, 0.29) == 29.0
    assert nearest_rank(values, 0.57) == 57.0
    # 0.07 * 100 is 7.000000000000001, which a bare ceil would send to rank 8.
    assert nearest_rank(values, 0.07) == 7.0


def test_inf_sorts_last_and_is_returned_when_the_rank_reaches_it():
    # 19 finite values 1..19 plus one inf: p95 rank 19 is still finite (19), p100 is inf.
    values = [float(i) for i in range(1, 20)] + [math.inf]
    assert nearest_rank(values, 0.95) == 19.0
    assert nearest_rank(values, 1.0) == math.inf
    # Two infs among 20: ranks 19 and 20 are both inf.
    two = [float(i) for i in range(1, 19)] + [math.inf, math.inf]
    assert nearest_rank(two, 0.95) == math.inf


def test_p99_is_none_below_the_minimum_count_and_present_at_it():
    below = latency_summary([float(i) for i in range(1, 100)], measured_requests=99)
    assert below["n"] == 99
    assert below["p99"] is None
    at = latency_summary([float(i) for i in range(1, 101)], measured_requests=100)
    assert at["n"] == 100
    # ceil(0.99 * 100) = 99.
    assert at["p99"] == 99.0


def test_summary_values_at_n_100():
    s = latency_summary([float(i) for i in range(1, 101)], measured_requests=100)
    # ranks: ceil(50)=50, ceil(90)=90, ceil(95)=95.
    assert (s["p50"], s["p90"], s["p95"]) == (50.0, 90.0, 95.0)


def test_min_n_for_p99_is_adjustable():
    assert latency_summary(ONE_TO_TWENTY, measured_requests=20, min_n_for_p99=20)["p99"] == 20.0


@pytest.mark.parametrize(
    "values, q, field",
    [
        ([], 0.5, "values"),
        ([1.0], 0, "q"),
        ([1.0], 1.5, "q"),
        ([1.0], -0.1, "q"),
        ([1.0], math.nan, "q"),
        ([1.0], "0.5", "q"),
        ([1.0, math.nan], 0.5, "values"),
        ([1.0, -2.0], 0.5, "values"),
    ],
)
def test_invalid_input_names_the_field(values, q, field):
    with pytest.raises(ValueError, match=f"^{field}"):
        nearest_rank(values, q)


def test_summary_refuses_empty_input():
    with pytest.raises(ValueError, match="^values"):
        latency_summary([], measured_requests=1)


def test_p99_is_gated_on_measured_requests_not_on_values():
    # Review of PR #5: 2 requests of 128 tokens give 254 inter-token gaps, but p99 needs 100
    # measured requests (spec 0003, Metrics).
    gaps = [float(i % 30) for i in range(254)]
    assert latency_summary(gaps, measured_requests=2)["p99"] is None
    s = latency_summary(gaps, measured_requests=100)
    assert s["p99"] is not None
    assert s["p99_note"] == "rests on few samples"
    assert latency_summary(gaps, measured_requests=2)["p99_note"] is None
