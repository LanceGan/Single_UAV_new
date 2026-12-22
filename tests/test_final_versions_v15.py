import numpy as np

import final_launch_profiles_v15 as profiles_v15
import simulation_protocol_v15 as protocol_v15
from final_sequences import solve_final_priga
from final_launch_profiles import DRM_HO_PROFILE
from simulation_protocol import PROTOCOL


def test_v14_protocol_and_drm_profile_remain_frozen():
    assert PROTOCOL.training_episodes == 1000
    assert PROTOCOL.training_seed == 1
    assert PROTOCOL.payloads("medium").tolist() == [
        92,
        97,
        108,
        94,
        80,
        71,
        75,
        83,
    ]
    assert PROTOCOL.payloads("high").tolist() == [
        102,
        108,
        147,
        138,
        132,
        118,
        127,
        128,
    ]
    assert DRM_HO_PROFILE.navigation_speed_floor_mps == 10.0
    assert DRM_HO_PROFILE.random_heading_residual_init is False


def test_v15_protocol_has_requested_payloads_budget_and_seed():
    protocol = protocol_v15.PROTOCOL_V15
    assert protocol.training_episodes == 3000
    assert protocol.training_seed == 42
    np.testing.assert_array_equal(
        protocol.payloads("low"),
        [42, 57, 25, 34, 44, 23, 39, 36],
    )
    np.testing.assert_array_equal(
        protocol.payloads("medium"),
        [73, 60, 136, 125, 55, 104, 63, 84],
    )
    np.testing.assert_array_equal(
        protocol.payloads("high"),
        [102, 104, 154, 135, 129, 130, 118, 128],
    )


def test_v15_drm_matches_continuous_benchmark_navigation_settings():
    profile = profiles_v15.DRM_HO_V15_PROFILE
    assert profile.variant == "paper_lookahead"
    assert profile.state_dim == 12
    assert profile.map_neighborhood_steps == 5
    assert profile.heading_representation == "target_bearing_residual"
    assert profile.heading_residual_limit_deg == 30.0
    assert profile.random_heading_residual_init is True
    assert profile.navigation_speed_floor_mps == 5.0
    assert profile.a2g_upload_slowdown_speed_mps == 0.0
    assert profile.a2g_potential_weight == 5.0
    assert profile.a2g_upload_margin_weight == 20.0
    assert profile.upload_delay_weight == 10.0
    assert profile.upload_rate_weight == 5.0


def test_v15_priga_orders_under_upload_gap_objective():
    expected = {
        "low": [1, 8, 6, 5, 3, 2, 7, 4],
        "medium": [1, 8, 6, 5, 4, 7, 2, 3],
        "high": [1, 8, 6, 5, 4, 7, 2, 3],
    }
    for level, expected_order in expected.items():
        order, _ = solve_final_priga(
            protocol_v15.PROTOCOL_V15.payloads(level),
            seed=protocol_v15.TRAINING_SEED,
        )
        assert order == expected_order
