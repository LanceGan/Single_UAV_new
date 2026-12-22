import json
import os
import subprocess
import sys

import numpy as np

import final_launch_profiles_v15 as profiles_v15
import simulation_protocol_v15 as protocol_v15
from discrete_actions import FINAL_ACTION_SCHEMA
from final_launch_profiles import capud_behavior_cli_args
from final_launch_profiles import (
    d3qn_behavior_cli_args,
    navigation_cli_args,
    sinr_behavior_cli_args,
)
from final_sequences import solve_final_priga
from final_launch_profiles import DRM_HO_PROFILE
from simulation_protocol import PROTOCOL
from Train_CAPUD import (
    _validate_required_cli,
    capud_config_from_args,
    create_parser,
)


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
    assert DRM_HO_PROFILE.capud_exploration_mode == "legacy_post_sample"
    assert DRM_HO_PROFILE.capud_auxiliary_reward_scale == 1.0
    assert DRM_HO_PROFILE.discrete_action_schema is None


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
    assert profile.heading_representation == "absolute"
    assert profile.heading_residual_limit_deg is None
    assert profile.random_heading_residual_init is False
    assert profile.exploration_strategy == "scheduled_adaptive"
    assert profile.exploration_angle_start_rad == 0.35
    assert profile.exploration_angle_end_rad == 0.15
    assert profile.exploration_speed_start_mps == 1.5
    assert profile.exploration_speed_end_mps == 0.75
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


def test_v15_capud_uses_repaired_on_policy_reward_and_termination_settings():
    profile = profiles_v15.CAPUD_PPO_V15_PROFILE
    assert profile.heading_representation == "absolute"
    assert profile.heading_residual_limit_deg is None
    assert profile.random_heading_residual_init is False
    assert profile.capud_exploration_mode == "policy_std"
    assert profile.capud_auxiliary_reward_scale == 0.01
    assert profile.capud_zone_reward_magnitude == 2.0
    assert profile.capud_progress_reward_weight == 0.0
    assert profile.capud_outage_penalty_weight == 5.0
    assert profile.capud_policy_std_gain == 2.0
    assert profile.ppo_entropy_coef == 0.02
    assert profile.ppo_initial_log_std_speed == -1.2
    assert profile.ppo_initial_log_std_heading == 0.15
    assert profile.ppo_log_std_min_speed == -1.5
    assert profile.ppo_log_std_min_heading == -0.4
    assert profile.contiguous_outage_penalty_cap == 1.5
    assert profile.infeasible_penalty == 5000.0
    assert profile.unvisited_point_penalty == 200.0

    args = capud_behavior_cli_args(profile)
    assert args[args.index("--capud_exploration_mode") + 1] == "policy_std"
    assert args[args.index("--capud_auxiliary_reward_scale") + 1] == "0.01"
    assert args[args.index("--capud_progress_reward_weight") + 1] == "0"
    assert args[args.index("--contiguous_outage_penalty_cap") + 1] == "1.5"
    assert args[args.index("--infeasible_penalty") + 1] == "5000"
    assert args[args.index("--unvisited_point_penalty") + 1] == "200"
    assert args[args.index("--entropy_coef") + 1] == "0.02"
    assert args[args.index("--initial_log_std_speed") + 1] == "-1.2"
    assert args[args.index("--initial_log_std_heading") + 1] == "0.15"
    assert args[args.index("--log_std_min_speed") + 1] == "-1.5"
    assert args[args.index("--log_std_min_heading") + 1] == "-0.4"

    parsed = create_parser().parse_args(
        [
            "--episodes",
            "2",
            "--eval_interval",
            "1",
            "--checkpoint_interval",
            "1",
            *args,
        ]
    )
    _validate_required_cli(parsed)
    config = capud_config_from_args(parsed)
    assert config.exploration_mode == "policy_std"
    assert config.reward_scale == 0.01
    assert config.progress_reward_weight == 0.0


def test_v15_sa_d3qn_requires_the_new_discrete_action_schema():
    profile = profiles_v15.SA_D3QN_V15_PROFILE
    assert profile.discrete_action_schema == FINAL_ACTION_SCHEMA
    assert profile.discrete_action_schema.startswith(
        "hover (0 m/s) + 8 absolute headings"
    )
    assert profile.navigation_heading_limit_deg == 180.0
    assert profile.epsilon_end == 0.15
    assert profile.epsilon_schedule == "episode"
    assert profile.epsilon_decay_fraction == 0.65
    args = d3qn_behavior_cli_args(profile)
    assert args[args.index("--navigation_heading_limit_deg") + 1] == "180"
    assert args[args.index("--epsilon_end") + 1] == "0.15"
    assert args[args.index("--epsilon_schedule") + 1] == "episode"
    assert args[args.index("--epsilon_decay_fraction") + 1] == "0.65"


def test_v15_all_learning_methods_use_full_heading_action_space():
    profiles = (
        profiles_v15.DRM_HO_V15_PROFILE,
        profiles_v15.EEGA_TD3_V15_PROFILE,
        profiles_v15.CAPUD_PPO_V15_PROFILE,
        profiles_v15.SA_D3QN_V15_PROFILE,
    )
    for profile in profiles:
        if profile.algorithm == "d3qn":
            assert profile.navigation_heading_limit_deg == 180.0
        else:
            assert profile.heading_representation == "absolute"
            assert profile.heading_residual_limit_deg is None


def test_v15_td3_exploration_cli_uses_unified_schedule():
    for profile in (
        profiles_v15.DRM_HO_V15_PROFILE,
        profiles_v15.EEGA_TD3_V15_PROFILE,
    ):
        args = [
            *navigation_cli_args(profile),
            *sinr_behavior_cli_args(profile),
        ]
        assert args[args.index("--heading_representation") + 1] == "absolute"
        assert "--heading_residual_limit_deg" not in args
        assert args[args.index("--exploration_strategy") + 1] == (
            "scheduled_adaptive"
        )
        assert args[args.index("--exploration_angle_start_rad") + 1] == "0.35"
        assert args[args.index("--exploration_angle_end_rad") + 1] == "0.15"
        assert args[args.index("--exploration_speed_start_mps") + 1] == "1.5"
        assert args[args.index("--exploration_speed_end_mps") + 1] == "0.75"


def test_v15_runtime_launcher_selects_five_unified_pipeline_matrix():
    script = """
import json
import run_final_e5 as matrix
from simulation_protocol import PROTOCOL
print(json.dumps({
    "version": PROTOCOL.version,
    "seed": PROTOCOL.training_seed,
    "episodes": PROTOCOL.training_episodes,
    "pipelines": [p.pipeline_id for p in matrix.official_pipelines()],
    "profile_version": matrix.launch_profiles.PROFILE_VERSION,
}))
"""
    environment = os.environ.copy()
    environment["SIMULATION_PROTOCOL_VERSION"] = "v15"
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=os.getcwd(),
        env=environment,
        check=True,
        capture_output=True,
        text=True,
    )
    payload = json.loads(result.stdout)
    assert payload["version"] == protocol_v15.PROTOCOL_VERSION
    assert payload["seed"] == 42
    assert payload["episodes"] == 3000
    assert payload["pipelines"] == [
        "drm_ho",
        "mco_astar_eeap_pso",
        "eega_td3",
        "capud_g2a_tsp_ppo",
        "sa_d3qn",
    ]
    assert payload["profile_version"] == profiles_v15.PROFILE_VERSION
