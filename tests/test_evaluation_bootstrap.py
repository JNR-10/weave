"""Step 3d of spec 0003: the two-level bootstrap and the quantile ratio.

Inputs are deterministic made-up latencies. Resample counts are small to keep the tests fast; one
test uses the default 10,000 on 5 x 20 values.
"""

import math
import random

import pytest

from weave.evaluation.bootstrap import (
    Interval,
    bootstrap_quantile_interval,
    bootstrap_ratio_interval,
    quantile_ratio,
    two_level_resample,
)


def arm(base: float, repeats: int = 5, per_repeat: int = 20) -> list[list[float]]:
    # Values base + 0..39 ms, shifted per repeat; always within [base, base + 39].
    return [[base + ((i * 7 + r * 3) % 40) for i in range(per_repeat)] for r in range(repeats)]


def test_interval_defined_property():
    assert Interval(1.0, 0.5, 2.0, 0.95).defined
    assert not Interval(None, None, None, 0.95).defined
    assert not Interval(1.0, None, 2.0, 0.95).defined


def test_two_level_resample_keeps_total_size_and_draws_from_the_data():
    repeats = [[1.0, 2.0, 3.0], [10.0, 20.0, 30.0, 40.0]]
    out = two_level_resample(repeats, random.Random(1))
    # 2 repeats drawn; each draw has its own size (3 or 4), so the total is 6, 7 or 8.
    assert 6 <= len(out) <= 8
    assert set(out) <= {1.0, 2.0, 3.0, 10.0, 20.0, 30.0, 40.0}


def test_two_level_resample_is_reproducible():
    repeats = arm(100.0, repeats=3, per_repeat=5)
    assert two_level_resample(repeats, random.Random(7)) == two_level_resample(
        repeats, random.Random(7)
    )


def test_same_seed_gives_identical_interval():
    repeats = arm(1000.0)
    first = bootstrap_quantile_interval(repeats, seed=11, n_resamples=500)
    second = bootstrap_quantile_interval(repeats, seed=11, n_resamples=500)
    assert first == second
    r1 = bootstrap_ratio_interval(arm(800.0), repeats, seed=11, n_resamples=500)
    r2 = bootstrap_ratio_interval(arm(800.0), repeats, seed=11, n_resamples=500)
    assert r1 == r2


def test_different_seeds_give_valid_intervals():
    repeats = arm(1000.0)
    for seed in (1, 2):
        interval = bootstrap_quantile_interval(repeats, seed=seed, n_resamples=500)
        assert interval.defined
        assert interval.low <= interval.high


def test_point_is_the_pooled_nearest_rank():
    # 5 repeats x 20 = 100 pooled values; the 95th smallest is the point.
    repeats = arm(1000.0)
    pooled = sorted(v for r in repeats for v in r)
    interval = bootstrap_quantile_interval(repeats, seed=3, n_resamples=200)
    assert interval.point == pooled[94]
    assert interval.confidence == 0.95


def test_identical_values_give_a_zero_width_interval():
    interval = bootstrap_quantile_interval([[500.0] * 20], seed=5, n_resamples=200)
    assert (interval.point, interval.low, interval.high) == (500.0, 500.0, 500.0)


def test_default_resample_count_on_five_by_twenty():
    interval = bootstrap_quantile_interval(arm(1000.0), seed=9)
    assert interval.defined
    assert 1000.0 <= interval.low <= interval.high <= 1039.0


def test_clearly_faster_candidate_lies_wholly_below_one():
    # Candidate values are within [800, 839] and reference within [1000, 1039], so every
    # resampled ratio is at most 839 / 1000 = 0.839.
    interval = bootstrap_ratio_interval(arm(800.0), arm(1000.0), seed=4, n_resamples=500)
    assert interval.defined
    assert interval.low <= interval.high < 1.0
    assert interval.point < 1.0


def test_clearly_slower_candidate_lies_wholly_above_one():
    interval = bootstrap_ratio_interval(arm(1000.0), arm(800.0), seed=4, n_resamples=500)
    assert interval.low > 1.0


def test_inf_over_inf_gives_an_undefined_interval():
    failing = [[math.inf] * 20 for _ in range(3)]
    interval = bootstrap_ratio_interval(failing, failing, seed=1, n_resamples=50, confidence=0.9)
    assert interval == Interval(None, None, None, 0.9)
    assert not interval.defined


def test_failing_candidate_over_a_healthy_reference_is_infinite():
    failing = [[math.inf] * 20]
    interval = bootstrap_ratio_interval(failing, arm(1000.0), seed=1, n_resamples=50)
    assert (interval.point, interval.low, interval.high) == (math.inf, math.inf, math.inf)


@pytest.mark.parametrize(
    "c, r, expected",
    [
        (80.0, 100.0, 0.8),
        (0.0, 100.0, 0.0),
        (math.inf, 100.0, math.inf),
        (100.0, math.inf, 0.0),
        (math.inf, math.inf, None),
    ],
)
def test_quantile_ratio(c, r, expected):
    assert quantile_ratio(c, r) == expected


@pytest.mark.parametrize("c, r, field", [(5.0, 0.0, "r"), (math.nan, 5.0, "c"), (5.0, -1.0, "r")])
def test_quantile_ratio_refuses_bad_input(c, r, field):
    with pytest.raises(ValueError, match=f"^{field}"):
        quantile_ratio(c, r)


@pytest.mark.parametrize(
    "repeats",
    [[], [[]], [[1.0], []], [[1.0, math.nan]], [[1.0, -2.0]]],
)
def test_invalid_repeats_are_refused(repeats):
    with pytest.raises(ValueError, match="repeats"):
        bootstrap_quantile_interval(repeats, seed=1, n_resamples=10)
    with pytest.raises(ValueError, match="repeats"):
        bootstrap_ratio_interval(repeats, [[1.0]], seed=1, n_resamples=10)
    with pytest.raises(ValueError, match="repeats"):
        bootstrap_ratio_interval([[1.0]], repeats, seed=1, n_resamples=10)
    with pytest.raises(ValueError, match="repeats"):
        two_level_resample(repeats, random.Random(1))


@pytest.mark.parametrize(
    "kwargs, field",
    [
        ({"n_resamples": 0}, "n_resamples"),
        ({"confidence": 0.0}, "confidence"),
        ({"confidence": 1.0}, "confidence"),
        ({"seed": 1.5}, "seed"),
    ],
)
def test_invalid_settings_name_the_field(kwargs, field):
    settings = {"seed": 1, "n_resamples": 10} | kwargs
    with pytest.raises(ValueError, match=f"^{field}"):
        bootstrap_quantile_interval([[1.0]], **settings)


def test_a_resample_where_both_arms_fail_at_the_quantile_counts_as_a_tie():
    # Review of PR #5: one failure per arm, candidate twice as fast. The pooled p95s are finite
    # (ratio about 0.52), but with seed 30 one of the 500 resamples draws the failed request 6+
    # times in both arms. That draw is a tie (ratio 1), not a reason to throw the whole interval
    # away; before the fix this returned Interval(None, None, None).
    def one_failure(base: float) -> list[list[float]]:
        repeats = [[base + ((i * 7 + r * 3) % 40) for i in range(20)] for r in range(5)]
        repeats[0][19] = math.inf
        return repeats

    interval = bootstrap_ratio_interval(
        one_failure(500.0), one_failure(1000.0), seed=30, n_resamples=500
    )
    assert interval.defined
    assert interval.point == pytest.approx(537.0 / 1037.0)  # 95th of 100 is offset 37
    assert 0.5 < interval.low <= interval.point <= interval.high < 0.55
