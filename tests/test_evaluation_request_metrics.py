"""Step 3b of spec 0003: per-request metrics, failures as infinite latency.

The numbers are made up (simulated) and worked by hand in the comments.
"""

import math

import pytest

from weave.evaluation.request_metrics import (
    RequestOutcome,
    failure_counts,
    itl_column,
    latency_column,
    tpot_ms,
)

A = RequestOutcome("success", ttft_ms=300.0, e2e_ms=2300.0, output_tokens=21, itl_ms=(95.0, 105.0))
B = RequestOutcome("success", ttft_ms=450.0, e2e_ms=450.0, output_tokens=1)
C = RequestOutcome("success", ttft_ms=250.0, e2e_ms=1250.0, output_tokens=11, itl_ms=(100.0,))
FAILED = RequestOutcome("failed")
OOM = RequestOutcome("oom")


def test_tpot_is_the_decode_time_per_token_after_the_first():
    # (2300 - 300) / (21 - 1) = 2000 / 20 = 100 ms.
    assert tpot_ms(A) == 100.0
    # (1250 - 250) / (11 - 1) = 1000 / 10 = 100 ms.
    assert tpot_ms(C) == 100.0


def test_tpot_of_a_one_token_success_is_undefined():
    assert tpot_ms(B) is None


@pytest.mark.parametrize("r", [FAILED, OOM])
def test_tpot_of_a_failure_is_infinite(r):
    assert tpot_ms(r) == math.inf


def test_latency_columns_turn_failures_into_inf():
    requests = [A, FAILED, C, OOM]
    assert latency_column(requests, "ttft_ms") == [300.0, math.inf, 250.0, math.inf]
    assert latency_column(requests, "e2e_ms") == [2300.0, math.inf, 1250.0, math.inf]
    assert latency_column(requests, "tpot_ms") == [100.0, math.inf, 100.0, math.inf]


def test_tpot_column_leaves_out_one_token_requests():
    assert latency_column([A, B, C], "tpot_ms") == [100.0, 100.0]
    # TTFT and end-to-end keep the 1-token request.
    assert latency_column([A, B, C], "ttft_ms") == [300.0, 450.0, 250.0]


def test_unknown_metric_is_refused():
    with pytest.raises(ValueError, match="^metric"):
        latency_column([A], "p95")


def test_itl_column_flattens_successes_and_adds_one_inf_per_failure():
    assert itl_column([A, FAILED, B, C, OOM]) == [95.0, 105.0, math.inf, 100.0, math.inf]


def test_failure_counts():
    assert failure_counts([A, FAILED, OOM, FAILED, C]) == {"failed": 2, "oom": 1, "total": 3}
    assert failure_counts([A]) == {"failed": 0, "oom": 0, "total": 0}


@pytest.mark.parametrize(
    "kwargs, field",
    [
        ({"status": "timeout"}, "status"),
        ({"status": "success", "e2e_ms": 5.0, "output_tokens": 2}, "ttft_ms"),
        ({"status": "success", "ttft_ms": 0.0, "e2e_ms": 5.0, "output_tokens": 2}, "ttft_ms"),
        ({"status": "success", "ttft_ms": 10.0, "output_tokens": 2}, "e2e_ms"),
        ({"status": "success", "ttft_ms": 10.0, "e2e_ms": 9.0, "output_tokens": 2}, "e2e_ms"),
        ({"status": "success", "ttft_ms": 10.0, "e2e_ms": 20.0}, "output_tokens"),
        (
            {"status": "success", "ttft_ms": 10.0, "e2e_ms": 20.0, "output_tokens": 0},
            "output_tokens",
        ),
        (
            {"status": "success", "ttft_ms": 10.0, "e2e_ms": 20.0, "output_tokens": 2.0},
            "output_tokens",
        ),
        (
            {
                "status": "success",
                "ttft_ms": 10.0,
                "e2e_ms": 20.0,
                "output_tokens": 3,
                "itl_ms": (5.0, -1.0),
            },
            r"itl_ms\[1\]",
        ),
        ({"status": "failed", "ttft_ms": 10.0}, "ttft_ms"),
        ({"status": "oom", "e2e_ms": 10.0}, "e2e_ms"),
        ({"status": "failed", "output_tokens": 3}, "output_tokens"),
        ({"status": "oom", "itl_ms": (1.0,)}, "itl_ms"),
    ],
)
def test_invalid_outcome_names_the_field(kwargs, field):
    with pytest.raises(ValueError, match=f"^{field}"):
        RequestOutcome(**kwargs)
