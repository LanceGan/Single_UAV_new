import math

import pytest

from evaluation_protocol import (
    action_repeat_count,
    probability_weighted_contiguous_outage_trace,
    data_rate_mb_s,
    equivalent_step_count,
    update_probability_weighted_contiguous_outage,
)


def test_dt01_scaling_preserves_physical_horizon():
    assert equivalent_step_count(2000, 0.5, 0.1) == 10000
    assert equivalent_step_count(1000, 0.5, 0.1) == 5000


def test_dt01_action_repeat_keeps_half_second_policy_interval():
    assert action_repeat_count(0.5, 0.1) == 5


def test_dt01_rejects_incompatible_interval():
    with pytest.raises(ValueError, match="integer multiple"):
        action_repeat_count(0.5, 0.3)


def test_data_rate_uses_megabytes_per_second():
    sinr_db = 10.0
    expected = 20.0 * math.log2(1.0 + 10.0) / 8.0
    assert data_rate_mb_s(sinr_db, 20.0) == pytest.approx(expected)


def test_probability_weighted_contiguous_outage_resets_at_recovery():
    current = update_probability_weighted_contiguous_outage(
        0.0, 0.55, 0.1, 0.5
    )
    assert current == pytest.approx(0.055)
    current = update_probability_weighted_contiguous_outage(
        current, 0.95, 0.1, 0.5
    )
    assert current == pytest.approx(0.150)
    assert update_probability_weighted_contiguous_outage(
        current, 0.49, 0.1, 0.5
    ) == 0.0


def test_probability_weighted_contiguous_trace_accepts_variable_intervals():
    current, peak = probability_weighted_contiguous_outage_trace(
        [0.8, 0.6, 0.4, 0.9],
        [0.1, 0.2, 0.1, 0.5],
        0.5,
    )
    assert current == pytest.approx([0.08, 0.20, 0.0, 0.45])
    assert peak == pytest.approx([0.08, 0.20, 0.20, 0.45])
