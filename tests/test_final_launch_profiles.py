import math

import torch

import final_launch_profiles as profiles
from evaluate_policy import load_actor
from simulation_protocol import PROTOCOL
from td3_actor import TargetBearingResidualActor


def _config(profile):
    nested_name = (
        "navigation_pretraining"
        if profile.algorithm == "ppo"
        else "target_bearing_pretraining"
    )
    config = {
        "algorithm": profile.algorithm,
        "a2g_blind": profile.a2g_blind,
        "state_dim": profile.state_dim,
        "heading_representation": profile.heading_representation,
        "heading_residual_limit_deg": profile.heading_residual_limit_deg,
        "target_bearing_pretrain_updates": (
            profile.target_bearing_pretrain_updates
        ),
        "target_bearing_pretrain_samples": profile.target_bearing_pretrain_samples,
        "target_bearing_anchor_weight": profile.target_bearing_anchor_weight,
        "random_heading_residual_init": profile.random_heading_residual_init,
        "variant": profile.variant,
        "map_neighborhood_steps": profile.map_neighborhood_steps,
        "acceptance_radius_m": profile.acceptance_radius_m,
        "arrival_mode": profile.arrival_mode,
        "navigation_speed_floor_mps": profile.navigation_speed_floor_mps,
        "navigation_goal_radius_m": profile.navigation_goal_radius_m,
        "safe_navigation_pretraining": profile.safe_navigation_pretraining,
        "actor_learning_rate": profile.actor_learning_rate,
        "critic_learning_rate": profile.critic_learning_rate,
        "actor_update_frequency": profile.actor_update_frequency,
        "rollback_on_regression": profile.rollback_on_regression,
        "learning_rate": profile.learning_rate,
        "navigation_heading_limit_deg": profile.navigation_heading_limit_deg,
        "progress_weight": profile.progress_weight,
        "outage_risk_weight": profile.outage_risk_weight,
        "contiguous_outage_weight": profile.contiguous_outage_weight,
        "a2g_potential_weight": profile.a2g_potential_weight,
        "a2g_upload_margin_weight": profile.a2g_upload_margin_weight,
        "a2g_upload_safety_margin_s": profile.a2g_upload_safety_margin_s,
        "a2g_upload_slowdown_speed_mps": (
            profile.a2g_upload_slowdown_speed_mps
        ),
        "upload_delay_weight": profile.upload_delay_weight,
        "upload_rate_weight": profile.upload_rate_weight,
        "upload_rate_reference_mb_s": profile.upload_rate_reference_mb_s,
        nested_name: {
            "updates": profile.target_bearing_pretrain_updates,
            "samples": profile.target_bearing_pretrain_samples,
        },
    }
    if profile.algorithm in ("td3", "td3_bc"):
        config.update(
            {
                "teacher": profile.teacher,
                "guide_prob": profile.guide_prob,
                "guide_min_prob": profile.guide_min_prob,
                "guided_warmup_episodes": profile.guided_warmup_episodes,
                "bc_weight": profile.bc_weight,
                "bc_min_weight": profile.bc_min_weight,
                "bc_decay_episodes": profile.bc_decay_episodes,
                "demo_fraction": profile.demo_fraction,
            }
        )
    elif profile.algorithm == "d3qn":
        config.update(
            {
                "teacher": "none",
                "pretrain_demo_episodes": 0,
                "pretrain_updates": 0,
                "n_step": profile.n_step,
                "action_repeat": profile.action_repeat,
                "epsilon_start": profile.epsilon_start,
                "epsilon_end": profile.epsilon_end,
                "epsilon_decay_steps": profile.epsilon_decay_steps,
                "target_bearing_outage_weight": (
                    profile.target_bearing_outage_weight
                ),
                "target_bearing_dagger_iterations": (
                    profile.target_bearing_dagger_iterations
                ),
                "mapguide_navigation_pretrain_trajectories": (
                    profile.mapguide_navigation_pretrain_trajectories
                ),
                "mapguide_navigation_pretrain_updates": (
                    profile.mapguide_navigation_pretrain_updates
                ),
            }
        )
    else:
        config.update(
            {
                "method": "capud_ppo",
                "capud_inspired": True,
                "capud_adaptation": {"source": "test"},
                "teacher": "none",
            }
        )
    return config


def test_all_e5_learning_profiles_round_trip():
    for profile in profiles.PROFILES.values():
        assert profiles.run_config_matches_profile(_config(profile), profile)


def test_profiles_isolate_a2g_knowledge():
    assert profiles.CA_TD3_PROFILE.state_dim == 14
    assert not profiles.CA_TD3_PROFILE.a2g_blind
    assert profiles.CA_TD3_PROFILE.variant == "AB"
    assert profiles.CA_TD3_PROFILE.map_neighborhood_steps == 5
    baselines = (
        profiles.CA_TD3_REPAIR_PROFILE,
        profiles.EEGA_TD3_REPAIR_PROFILE,
        profiles.CAPUD_PPO_PROFILE,
        profiles.SA_D3QN_REPAIR_PROFILE,
    )
    for profile in baselines:
        assert profile.variant == "baseline"
        assert profile.map_neighborhood_steps == 1
    for profile in (
        profiles.CA_TD3_E5_BLIND_PROFILE,
        profiles.EEGA_TD3_PROFILE,
        profiles.CAPUD_PPO_PROFILE,
        profiles.SA_D3QN_PROFILE,
    ):
        assert profile.state_dim == 7
        assert profile.a2g_blind


def test_drm_ho_removes_lookahead_and_strengthens_guidance():
    profile = profiles.DRM_HO_PROFILE
    assert profile.state_dim == 8
    assert profile.variant == "baseline"
    assert profile.map_neighborhood_steps == 1
    assert profile.heading_representation == "target_bearing_residual"
    assert profile.heading_residual_limit_deg == 30.0
    assert profile.navigation_speed_floor_mps == 10.0
    assert profile.random_heading_residual_init is False
    assert profile.outage_risk_weight == 40.0
    assert profile.contiguous_outage_weight == 200.0
    assert profile.a2g_potential_weight == 20.0
    assert profile.a2g_upload_margin_weight == 100.0
    assert profile.a2g_upload_safety_margin_s == 2.0
    assert profile.a2g_upload_slowdown_speed_mps == 0.0
    assert profile.upload_rate_weight == 10.0


def test_a2g_upload_margin_is_drm_only_and_slowdown_is_disabled():
    args = profiles.navigation_cli_args(profiles.DRM_HO_PROFILE)
    assert "--a2g_upload_slowdown_speed_mps" not in args
    assert profiles.DRM_HO_PROFILE.a2g_upload_margin_weight == 100.0
    assert profiles.DRM_HO_PROFILE.a2g_upload_slowdown_speed_mps == 0.0

    for profile in (
        profiles.CA_TD3_E5_BLIND_PROFILE,
        profiles.EEGA_TD3_REPAIR_PROFILE,
        profiles.CAPUD_PPO_E5_PROFILE,
        profiles.SA_D3QN_REPAIR_PROFILE,
        profiles.DRM_HO_A2G_BLIND_ABLATION_PROFILE,
    ):
        assert profile.a2g_upload_margin_weight == 0.0
        assert profile.a2g_upload_slowdown_speed_mps == 0.0
        assert "--a2g_upload_slowdown_speed_mps" not in (
            profiles.navigation_cli_args(profile)
        )


def test_all_profiles_disable_navigation_pretraining():
    for profile in profiles.PROFILES.values():
        assert profile.target_bearing_pretrain_updates == 0
        assert profile.target_bearing_anchor_weight == 0.0
        assert profile.safe_navigation_pretraining is False
        assert profile.teacher == "none"
        assert profile.guide_prob == 0.0


def test_profiles_freeze_reward_and_disable_rollback():
    for profile in profiles.PROFILES.values():
        assert profile.progress_weight == 4.0
        assert profile.outage_risk_weight == 40.0
        assert profile.contiguous_outage_weight == 200.0
        expected_upload_delay = (
            0.0
            if profile.name == "drm_ho_a2g_blind_ablation"
            else 10.0
        )
        assert profile.upload_delay_weight == expected_upload_delay
        expected_margin_weight = (
            100.0 if profile.name == "drm_ho_no_lookahead_guidance" else 0.0
        )
        assert profile.a2g_upload_margin_weight == expected_margin_weight
        assert profile.rollback_on_regression is False
    assert profiles.DRM_HO_PROFILE.upload_delay_weight == 10.0
    assert profiles.DRM_HO_PROFILE.a2g_potential_weight == 20.0
    assert profiles.DRM_HO_PROFILE.upload_rate_weight == 10.0
    assert profiles.CA_TD3_PROFILE.a2g_potential_weight == 10.0
    assert profiles.CA_TD3_PROFILE.upload_rate_weight == 5.0
    assert profiles.CA_TD3_REPAIR_PROFILE.a2g_potential_weight == 0.0
    assert profiles.CA_TD3_E5_BLIND_PROFILE.a2g_potential_weight == 0.0
    assert profiles.CA_TD3_E5_BLIND_PROFILE.upload_rate_weight == 0.0
    for profile in (
        profiles.EEGA_TD3_PROFILE,
        profiles.CAPUD_PPO_PROFILE,
        profiles.SA_D3QN_PROFILE,
    ):
        assert profile.a2g_potential_weight == 0.0
        assert profile.upload_rate_weight == 0.0


def test_drm_a2g_blind_ablation_removes_every_a2g_guidance_path():
    aware = profiles.DRM_HO_PROFILE
    blind = profiles.DRM_HO_A2G_BLIND_ABLATION_PROFILE

    assert blind.state_dim == aware.state_dim - 1
    assert blind.a2g_blind and not aware.a2g_blind
    assert blind.variant == aware.variant == "baseline"
    assert blind.map_neighborhood_steps == aware.map_neighborhood_steps == 1
    assert blind.a2g_potential_weight == 0.0
    assert blind.a2g_upload_margin_weight == 0.0
    assert blind.a2g_upload_slowdown_speed_mps == 0.0
    assert blind.upload_delay_weight == 0.0
    assert blind.upload_rate_weight == 0.0


def test_e5_distance_pipeline_is_a2g_blind_without_changing_e3_visible_profile():
    assert not profiles.CA_TD3_REPAIR_PROFILE.a2g_blind
    assert profiles.CA_TD3_E5_BLIND_PROFILE.a2g_blind
    assert profiles.CA_TD3_E5_BLIND_PROFILE.state_dim == 7
    assert profiles.CA_TD3_E5_BLIND_PROFILE.a2g_potential_weight == 0.0
    assert profiles.CA_TD3_E5_BLIND_PROFILE.upload_rate_weight == 0.0


def test_capud_profile_uses_common_navigation_interface():
    profile = profiles.CAPUD_PPO_E5_PROFILE
    assert profile.heading_representation == "target_bearing_residual"
    assert profile.heading_residual_limit_deg == 30.0
    assert profile.navigation_speed_floor_mps == 5.0
    assert profile.navigation_goal_radius_m == 10.0
    assert profile.random_heading_residual_init is True
    assert profile.capud_exploration_mode == "legacy_post_sample"
    assert profile.capud_auxiliary_reward_scale == 1.0
    assert profile.capud_progress_reward_weight == 0.02
    assert profile.contiguous_outage_penalty_cap is None
    assert profile.infeasible_penalty == 1000.0
    assert profile.unvisited_point_penalty == 0.0


def test_final_learning_profiles_use_mixed_heading_parameterization():
    assert profiles.CA_TD3_PROFILE.heading_representation == (
        "target_bearing_residual"
    )
    assert profiles.CA_TD3_PROFILE.heading_residual_limit_deg == 30.0
    assert profiles.CA_TD3_REPAIR_PROFILE.heading_representation == (
        "target_bearing_residual"
    )
    assert profiles.CA_TD3_REPAIR_PROFILE.heading_residual_limit_deg == 30.0
    assert profiles.CA_TD3_E5_BLIND_PROFILE.heading_representation == (
        "target_bearing_residual"
    )
    assert profiles.CA_TD3_E5_BLIND_PROFILE.heading_residual_limit_deg == 30.0
    assert profiles.CA_TD3_E5_BLIND_PROFILE.navigation_speed_floor_mps == 5.0
    assert profiles.CA_TD3_E5_BLIND_PROFILE.random_heading_residual_init
    assert profiles.EEGA_TD3_REPAIR_PROFILE.heading_representation == (
        "target_bearing_residual"
    )
    assert profiles.EEGA_TD3_REPAIR_PROFILE.heading_residual_limit_deg == 30.0
    assert profiles.EEGA_TD3_REPAIR_PROFILE.navigation_speed_floor_mps == 5.0
    assert profiles.EEGA_TD3_REPAIR_PROFILE.random_heading_residual_init
    assert profiles.CAPUD_PPO_E5_PROFILE.heading_representation == (
        "target_bearing_residual"
    )
    assert profiles.CAPUD_PPO_E5_PROFILE.heading_residual_limit_deg == 30.0
    assert profiles.CAPUD_PPO_E5_PROFILE.navigation_speed_floor_mps == 5.0
    assert profiles.CAPUD_PPO_E5_PROFILE.random_heading_residual_init
    assert profiles.SA_D3QN_REPAIR_PROFILE.navigation_heading_limit_deg == 30.0


def test_d3qn_profile_uses_standard_epsilon_decay_and_no_demo_teacher():
    args = profiles.d3qn_behavior_cli_args()
    assert args[args.index("--teacher") + 1] == "none"
    assert args[args.index("--pretrain_demo_episodes") + 1] == "0"
    assert args[args.index("--pretrain_updates") + 1] == "0"
    assert args[args.index("--epsilon_start") + 1] == "1"
    assert args[args.index("--epsilon_end") + 1] == "0.05"
    assert args[args.index("--epsilon_decay_steps") + 1] == "300000"


def test_profile_rejects_capud_that_reads_a2g_map():
    profile = profiles.CAPUD_PPO_PROFILE
    config = _config(profile)
    config["a2g_blind"] = False
    assert not profiles.run_config_matches_profile(config, profile)


def test_profile_rejects_wrong_dual_lookahead_horizon():
    profile = profiles.CA_TD3_PROFILE
    config = _config(profile)
    config["map_neighborhood_steps"] = 4
    assert not profiles.run_config_matches_profile(config, profile)


def test_v15_profile_does_not_absorb_lookahead_ablation_arms():
    from dataclasses import asdict

    import final_launch_profiles_v15 as profiles_v15

    profile = profiles_v15.DRM_HO_V15_PROFILE
    config = asdict(profile)
    assert profiles_v15.run_config_matches_profile(config, profile)

    config.update(
        {
            "lookahead_enabled": False,
            "lookahead_directions": None,
            "lookahead_samples": None,
        }
    )
    assert not profiles_v15.run_config_matches_profile(config, profile)

    config.update(
        {
            "lookahead_enabled": True,
            "lookahead_directions": 4,
            "lookahead_samples": 5,
        }
    )
    assert not profiles_v15.run_config_matches_profile(config, profile)

    config.update(
        {
            "lookahead_enabled": True,
            "lookahead_directions": 8,
            "lookahead_samples": 5,
        }
    )
    assert profiles_v15.run_config_matches_profile(config, profile)


def test_profile_rejects_old_mapguide_d3qn_pretraining():
    profile = profiles.SA_D3QN_PROFILE
    config = _config(profile)
    config["teacher"] = "mapguide"
    config["pretrain_demo_episodes"] = 40
    config["pretrain_updates"] = 20_000
    assert not profiles.run_config_matches_profile(config, profile)


def test_target_bearing_actor_round_trips_through_evaluation_loader(tmp_path):
    max_action = torch.tensor(
        [PROTOCOL.speed_max_mps, math.pi],
        dtype=torch.float32,
    )
    actor = TargetBearingResidualActor(
        profiles.CA_TD3_PROFILE.state_dim,
        64,
        max_action,
        heading_residual_limit_rad=math.radians(30.0),
    )
    actor.heading_residual_head.bias.data.fill_(0.25)
    checkpoint = tmp_path / "residual_actor.pth"
    torch.save(actor.state_dict(), checkpoint)
    state = torch.tensor(
        [[
            0.5,
            0.5,
            0.2,
            -0.1,
            40.0,
            1.0,
            10.0,
            0.2,
                *([0.5] * 6),
        ]],
        dtype=torch.float32,
    )

    actor.eval()
    loaded = load_actor(
        checkpoint,
        state_dim=profiles.CA_TD3_PROFILE.state_dim,
        net_width=64,
        algorithm="td3_bc",
        max_action_value=PROTOCOL.speed_max_mps,
        final_action_order=True,
        heading_representation="target_bearing_residual",
        heading_residual_limit_rad=math.radians(30.0),
    )

    assert torch.allclose(actor(state), loaded(state), atol=1e-6)
