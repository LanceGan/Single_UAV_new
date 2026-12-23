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
    assert protocol.training_seed == 1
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
    assert profile.random_heading_residual_init is False
    assert profile.exploration_strategy == "scheduled_adaptive"
    assert profile.exploration_angle_start_rad == 0.35
    assert profile.exploration_angle_end_rad == 0.15
    assert profile.exploration_speed_start_mps == 1.5
    assert profile.exploration_speed_end_mps == 0.75
    assert profile.navigation_speed_floor_mps == 10.0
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
    assert profile.state_dim == 7
    assert profile.heading_representation == "target_bearing_residual"
    assert profile.heading_residual_limit_deg == 30.0
    assert profile.random_heading_residual_init is True
    assert profile.g2a_bs_control is False
    assert profile.g2a_bs_count == 4
    assert profile.capud_conditional_reward is False
    assert profile.capud_paper_exploration_gate is False
    assert profile.exploration_strategy == "scheduled_adaptive"
    assert profile.exploration_angle_start_rad == 0.35
    assert profile.exploration_angle_end_rad == 0.15
    assert profile.exploration_speed_start_mps == 1.5
    assert profile.exploration_speed_end_mps == 0.75
    assert profile.exploration_decay_fraction == 0.65
    assert profile.capud_poor_sinr_db == 0.0
    assert profile.capud_good_sinr_db == 10.0
    assert profile.capud_excellent_sinr_db == 20.0
    assert profile.capud_paper_core_version == (
        "capud-p3-continuous-shared-reward-td3-exploration-v6"
    )
    assert profile.capud_exploration_mode == "scheduled_physical"
    assert profile.capud_auxiliary_reward_scale == 0.01
    assert profile.capud_zone_reward_magnitude == 0.0
    assert profile.capud_progress_reward_weight == 0.0
    assert profile.capud_outage_penalty_weight == 0.0
    assert profile.capud_policy_std_gain == 1.0
    assert profile.capud_mu_progress == 10.0
    assert profile.capud_mu_handover == 1.0
    assert profile.capud_mu_good_sinr == 0.01
    assert profile.capud_mu_low_sinr == 0.1
    assert profile.ppo_entropy_coef == 0.005
    assert profile.ppo_initial_log_std_speed == -1.2
    assert profile.ppo_initial_log_std_heading == 0.15
    assert profile.ppo_log_std_min_speed == -1.5
    assert profile.ppo_log_std_min_heading == -0.4
    assert profile.contiguous_outage_penalty_cap is None
    assert profile.infeasible_penalty == 1000.0
    assert profile.unvisited_point_penalty == 0.0

    args = capud_behavior_cli_args(profile)
    assert "--g2a_bs_control" not in args
    assert "--g2a_bs_count" not in args
    assert "--capud_conditional_reward" not in args
    assert "--capud_paper_exploration_gate" not in args
    assert "--capud_good_sinr_db" not in args
    assert "--capud_excellent_sinr_db" not in args
    assert args[args.index("--capud_exploration_mode") + 1] == "scheduled_physical"
    assert args[args.index("--exploration_strategy") + 1] == "scheduled_adaptive"
    assert args[args.index("--exploration_angle_start_rad") + 1] == "0.35"
    assert args[args.index("--exploration_angle_end_rad") + 1] == "0.15"
    assert args[args.index("--exploration_speed_start_mps") + 1] == "1.5"
    assert args[args.index("--exploration_speed_end_mps") + 1] == "0.75"
    assert args[args.index("--exploration_decay_fraction") + 1] == "0.65"
    assert args[args.index("--capud_auxiliary_reward_scale") + 1] == "0.01"
    assert args[args.index("--capud_progress_reward_weight") + 1] == "0"
    assert "--contiguous_outage_penalty_cap" not in args
    assert "--infeasible_penalty" not in args
    assert "--unvisited_point_penalty" not in args
    assert args[args.index("--entropy_coef") + 1] == "0.005"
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
            *navigation_cli_args(profile),
            *args,
        ]
    )
    _validate_required_cli(parsed)
    config = capud_config_from_args(parsed)
    assert config.hybrid_association is False
    assert config.bs_count == 4
    assert config.conditional_reward is False
    assert config.paper_exploration_gate is False
    assert config.exploration_mode == "scheduled_physical"
    assert config.exploration_angle_start_rad == 0.35
    assert config.exploration_angle_end_rad == 0.15
    assert config.exploration_speed_start_mps == 1.5
    assert config.exploration_speed_end_mps == 0.75
    assert config.exploration_decay_fraction == 0.65
    assert config.poor_sinr_db == 0.0
    assert config.good_sinr_db == 10.0
    assert config.excellent_sinr_db == 20.0
    assert config.mu_progress == 10.0
    assert config.mu_handover == 1.0
    assert config.mu_good_sinr == 0.01
    assert config.mu_low_sinr == 0.1
    assert config.exploration_mode == "scheduled_physical"
    assert config.reward_scale == 0.01
    assert config.progress_reward_weight == 0.0
    assert parsed.contiguous_outage_penalty_cap is None
    assert parsed.infeasible_penalty == 1000.0
    assert parsed.unvisited_point_penalty == 0.0


def test_v15_capud_reward_matches_eega_shared_g2a_terms():
    capud = profiles_v15.CAPUD_PPO_V15_PROFILE
    eega = profiles_v15.EEGA_TD3_V15_PROFILE
    for key in (
        "progress_weight",
        "outage_risk_weight",
        "contiguous_outage_weight",
        "contiguous_outage_penalty_cap",
        "infeasible_penalty",
        "unvisited_point_penalty",
        "upload_delay_weight",
        "upload_rate_weight",
    ):
        assert getattr(capud, key) == getattr(eega, key)
    assert capud.capud_conditional_reward is False
    assert capud.capud_zone_reward_magnitude == 0.0
    assert capud.capud_progress_reward_weight == 0.0
    assert capud.capud_outage_penalty_weight == 0.0


def test_v15_sa_d3qn_requires_the_new_discrete_action_schema():
    profile = profiles_v15.SA_D3QN_V15_PROFILE
    assert profile.discrete_action_schema == FINAL_ACTION_SCHEMA
    assert profile.discrete_action_schema.startswith(
        "hover (0 m/s) + 8 absolute headings"
    )
    assert profile.navigation_heading_limit_deg == 30.0
    assert profile.epsilon_end == 0.15
    assert profile.epsilon_schedule == "episode"
    assert profile.epsilon_decay_fraction == 0.65
    args = d3qn_behavior_cli_args(profile)
    assert args[args.index("--navigation_heading_limit_deg") + 1] == "30"
    assert args[args.index("--epsilon_end") + 1] == "0.15"
    assert args[args.index("--epsilon_schedule") + 1] == "episode"
    assert args[args.index("--epsilon_decay_fraction") + 1] == "0.65"


def test_v15_all_learning_methods_restore_v14_relative_heading():
    profiles = (
        profiles_v15.DRM_HO_V15_PROFILE,
        profiles_v15.EEGA_TD3_V15_PROFILE,
        profiles_v15.CAPUD_PPO_V15_PROFILE,
        profiles_v15.SA_D3QN_V15_PROFILE,
    )
    for profile in profiles:
        if profile.algorithm == "d3qn":
            assert profile.navigation_heading_limit_deg == 30.0
        else:
            assert profile.heading_representation == "target_bearing_residual"
            assert profile.heading_residual_limit_deg == 30.0


def test_v15_td3_exploration_cli_uses_unified_schedule():
    for profile in (
        profiles_v15.DRM_HO_V15_PROFILE,
        profiles_v15.EEGA_TD3_V15_PROFILE,
    ):
        args = [
            *navigation_cli_args(profile),
            *sinr_behavior_cli_args(profile),
        ]
        assert args[args.index("--heading_representation") + 1] == (
            "target_bearing_residual"
        )
        assert args[args.index("--heading_residual_limit_deg") + 1] == "30"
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
    assert payload["seed"] == 1
    assert payload["episodes"] == 3000
    assert payload["pipelines"] == [
        "drm_ho",
        "mco_astar_eeap_pso",
        "eega_td3",
        "capud_g2a_tsp_ppo",
        "sa_d3qn",
    ]
    assert payload["profile_version"] == profiles_v15.PROFILE_VERSION


def test_v15_short_gate_covers_four_learners_at_all_levels():
    script = """
import json
import run_e5_navigation_gate as gate

orders = {
    pipeline_id: {
        level: {"order": [1, 8, 6, 5, 2, 7, 3, 4], "meta": {}}
        for level in ("low", "medium", "high")
    }
    for pipeline_id in gate.GATE_PIPELINES
}
jobs = gate.build_jobs(
    python="python3",
    levels=("low", "medium", "high"),
    orders=orders,
)
records = []
for job in jobs:
    command = list(job.command)
    def option(flag):
        return command[command.index(flag) + 1] if flag in command else None
    records.append({
        "job_id": job.job_id,
        "episodes": option("--episodes"),
        "eval_interval": option("--eval_interval"),
        "heading": option("--heading_representation"),
        "residual": option("--heading_residual_limit_deg"),
        "d3qn_limit": option("--navigation_heading_limit_deg"),
    })
print(json.dumps({
    "profile_version": gate.PROFILE_VERSION,
    "gate_root": str(gate.GATE_ROOT),
    "pipelines": list(gate.GATE_PIPELINES),
    "jobs": records,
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
    assert payload["profile_version"] == profiles_v15.PROFILE_VERSION
    assert payload["pipelines"] == [
        "drm_ho",
        "eega_td3",
        "capud_g2a_tsp_ppo",
        "sa_d3qn",
    ]
    assert len(payload["jobs"]) == 12
    assert (
        "e5-v15-relative-heading-seed1-speedfloor10-unified-reward-"
        "short-100ep-v1"
        in payload["gate_root"]
    )
    for job in payload["jobs"]:
        assert job["episodes"] == "100"
        assert job["eval_interval"] == "5"
        if job["job_id"].startswith("sa_d3qn/"):
            assert job["d3qn_limit"] == "30"
        else:
            assert job["heading"] == "target_bearing_residual"
            assert job["residual"] == "30"
