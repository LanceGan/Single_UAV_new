import math

import pytest

from evaluation_protocol import (
    action_repeat_count,
    data_rate_mb_s,
    equivalent_step_count,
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
