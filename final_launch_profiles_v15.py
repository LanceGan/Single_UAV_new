"""Side-by-side v15 learning-profile candidate.

This module records the requested next-version changes while preserving the
v14 profiles in ``final_launch_profiles.py`` for existing results.
"""

from __future__ import annotations

from dataclasses import asdict, replace

import final_launch_profiles as v14
from discrete_actions import FINAL_ACTION_SCHEMA


PROFILE_VERSION = (
    "e5-official-v15-priga2-hotspots-3000ep-seed1-"
    "paper-lookahead-relative-heading-high-exploration-v4"
)

DRM_HO_V15_PROFILE = replace(
    v14.DRM_HO_PROFILE,
    name="drm_ho_v15_paper_lookahead",
    state_dim=12,
    variant="paper_lookahead",
    map_neighborhood_steps=5,
    heading_representation="target_bearing_residual",
    heading_residual_limit_deg=30.0,
    random_heading_residual_init=False,
    navigation_speed_floor_mps=10.0,
    exploration_strategy="scheduled_adaptive",
    exploration_angle_start_rad=0.35,
    exploration_angle_end_rad=0.15,
    exploration_speed_start_mps=1.5,
    exploration_speed_end_mps=0.75,
    exploration_decay_fraction=0.65,
    exploration_stagnation_window=50,
    exploration_stagnation_patience=3,
    exploration_stagnation_boost=1.5,
    exploration_stagnation_max_boost=2.0,
    a2g_potential_weight=5.0,
    a2g_upload_margin_weight=20.0,
    a2g_upload_safety_margin_s=2.0,
    a2g_upload_slowdown_speed_mps=0.0,
    upload_delay_weight=10.0,
    upload_rate_weight=5.0,
    upload_rate_reference_mb_s=10.0,
)

DRM_HO_V15_A2G_BLIND_PROFILE = replace(
    DRM_HO_V15_PROFILE,
    name="drm_ho_v15_a2g_blind",
    a2g_blind=True,
    state_dim=12,
    a2g_potential_weight=0.0,
    a2g_upload_margin_weight=0.0,
    a2g_upload_slowdown_speed_mps=0.0,
    upload_rate_weight=0.0,
)

EEGA_TD3_V15_PROFILE = replace(
    v14.EEGA_TD3_REPAIR_PROFILE,
    name="eega_td3_v15",
    heading_representation="target_bearing_residual",
    heading_residual_limit_deg=30.0,
    random_heading_residual_init=True,
    exploration_strategy="scheduled_adaptive",
    exploration_angle_start_rad=0.35,
    exploration_angle_end_rad=0.15,
    exploration_speed_start_mps=1.5,
    exploration_speed_end_mps=0.75,
    exploration_decay_fraction=0.65,
    exploration_stagnation_window=50,
    exploration_stagnation_patience=3,
    exploration_stagnation_boost=1.5,
    exploration_stagnation_max_boost=2.0,
)

CAPUD_PPO_V15_PROFILE = replace(
    v14.CAPUD_PPO_E5_PROFILE,
    name="capud_ppo_v15",
    state_dim=7,
    heading_representation="target_bearing_residual",
    heading_residual_limit_deg=30.0,
    random_heading_residual_init=True,
    exploration_strategy="scheduled_adaptive",
    exploration_angle_start_rad=0.35,
    exploration_angle_end_rad=0.15,
    exploration_speed_start_mps=1.5,
    exploration_speed_end_mps=0.75,
    exploration_decay_fraction=0.65,
    exploration_stagnation_window=50,
    exploration_stagnation_patience=3,
    exploration_stagnation_boost=1.5,
    exploration_stagnation_max_boost=2.0,
    g2a_bs_control=False,
    g2a_bs_count=4,
    capud_conditional_reward=False,
    capud_paper_exploration_gate=False,
    capud_poor_sinr_db=0.0,
    capud_good_sinr_db=10.0,
    capud_excellent_sinr_db=20.0,
    capud_paper_core_version=(
        "capud-p3-continuous-shared-reward-td3-exploration-v6"
    ),
    capud_exploration_mode="scheduled_physical",
    capud_auxiliary_reward_scale=0.01,
    capud_zone_reward_magnitude=0.0,
    capud_progress_reward_weight=0.0,
    capud_outage_penalty_weight=0.0,
    capud_policy_std_gain=1.0,
    ppo_entropy_coef=0.005,
    ppo_initial_log_std_speed=-1.2,
    ppo_initial_log_std_heading=0.15,
    ppo_log_std_min_speed=-1.5,
    ppo_log_std_min_heading=-0.4,
)

SA_D3QN_V15_PROFILE = replace(
    v14.SA_D3QN_REPAIR_PROFILE,
    name="sa_d3qn_v15",
    discrete_action_schema=FINAL_ACTION_SCHEMA,
    navigation_heading_limit_deg=30.0,
    epsilon_end=0.15,
    epsilon_schedule="episode",
    epsilon_decay_fraction=0.65,
)

CA_TD3_BLIND_V15_PROFILE = replace(
    v14.CA_TD3_E5_BLIND_PROFILE,
    name="ca_td3_e5_blind_v15",
    heading_representation="target_bearing_residual",
    heading_residual_limit_deg=30.0,
    random_heading_residual_init=True,
    exploration_strategy="scheduled_adaptive",
    exploration_angle_start_rad=0.35,
    exploration_angle_end_rad=0.15,
    exploration_speed_start_mps=1.5,
    exploration_speed_end_mps=0.75,
    exploration_decay_fraction=0.65,
    exploration_stagnation_window=50,
    exploration_stagnation_patience=3,
    exploration_stagnation_boost=1.5,
    exploration_stagnation_max_boost=2.0,
)

PROFILES_V15 = {
    profile.name: profile
    for profile in (
        DRM_HO_V15_PROFILE,
        EEGA_TD3_V15_PROFILE,
        CAPUD_PPO_V15_PROFILE,
        SA_D3QN_V15_PROFILE,
        CA_TD3_BLIND_V15_PROFILE,
    )
}

# Compatibility aliases consumed by the shared final-E5 launcher.
DRM_HO_PROFILE = DRM_HO_V15_PROFILE
EEGA_TD3_REPAIR_PROFILE = EEGA_TD3_V15_PROFILE
CAPUD_PPO_E5_PROFILE = CAPUD_PPO_V15_PROFILE
SA_D3QN_REPAIR_PROFILE = SA_D3QN_V15_PROFILE
CA_TD3_E5_BLIND_PROFILE = CA_TD3_BLIND_V15_PROFILE
CA_TD3_PROFILE = CA_TD3_BLIND_V15_PROFILE
CA_TD3_REPAIR_PROFILE = CA_TD3_BLIND_V15_PROFILE
PROFILES = {
    profile.name: profile for profile in PROFILES_V15.values()
}

navigation_cli_args = v14.navigation_cli_args
reward_cli_args = v14.reward_cli_args
sinr_behavior_cli_args = v14.sinr_behavior_cli_args
d3qn_behavior_cli_args = v14.d3qn_behavior_cli_args
capud_behavior_cli_args = v14.capud_behavior_cli_args
run_config_matches_profile = v14.run_config_matches_profile


def get_profile(name: str) -> v14.LaunchProfile:
    try:
        return PROFILES_V15[str(name)]
    except KeyError as exc:
        raise ValueError(f"unknown v15 launch profile: {name!r}") from exc


def profile_metadata(profile: v14.LaunchProfile | str) -> dict:
    if isinstance(profile, str):
        profile = get_profile(profile)
    return {
        "version": PROFILE_VERSION,
        **asdict(profile),
    }


def validate_v15_profiles() -> None:
    if DRM_HO_V15_PROFILE.state_dim != 12:
        raise ValueError("v15 DRM-HO paper lookahead requires 12D state")
    if DRM_HO_V15_PROFILE.variant != "paper_lookahead":
        raise ValueError("v15 DRM-HO must use paper_lookahead")
    if DRM_HO_V15_PROFILE.map_neighborhood_steps != 5:
        raise ValueError("v15 DRM-HO must use five lookahead samples")
    continuous_profiles = (
        DRM_HO_V15_PROFILE,
        EEGA_TD3_V15_PROFILE,
        CAPUD_PPO_V15_PROFILE,
        CA_TD3_BLIND_V15_PROFILE,
    )
    for profile in continuous_profiles:
        if profile.heading_representation != "target_bearing_residual":
            raise ValueError(
                f"{profile.name} must use v14 target-bearing residual heading"
            )
        if profile.heading_residual_limit_deg != 30.0:
            raise ValueError(
                f"{profile.name} must use a 30-degree heading residual cone"
            )
        expected_random_init = profile is not DRM_HO_V15_PROFILE
        if profile.random_heading_residual_init != expected_random_init:
            raise ValueError(
                f"{profile.name} residual heading initialization drifted"
            )
    for profile in (
        DRM_HO_V15_PROFILE,
        EEGA_TD3_V15_PROFILE,
        CA_TD3_BLIND_V15_PROFILE,
    ):
        if profile.exploration_strategy != "scheduled_adaptive":
            raise ValueError(
                f"{profile.name} must use scheduled adaptive exploration"
            )
        if (
            profile.exploration_angle_start_rad != 0.35
            or profile.exploration_angle_end_rad != 0.15
            or profile.exploration_decay_fraction != 0.65
        ):
            raise ValueError(
                f"{profile.name} exploration schedule drifted"
            )
    if DRM_HO_V15_PROFILE.navigation_speed_floor_mps != 10.0:
        raise ValueError("v15 DRM-HO remote speed floor must be 10 m/s")
    if DRM_HO_V15_PROFILE.a2g_upload_slowdown_speed_mps != 0.0:
        raise ValueError("v15 DRM-HO upload-tightening slowdown must be off")
    if DRM_HO_V15_PROFILE.a2g_potential_weight != 5.0:
        raise ValueError("v15 DRM-HO A2G potential weight must be 5")
    if DRM_HO_V15_PROFILE.a2g_upload_margin_weight != 20.0:
        raise ValueError("v15 DRM-HO upload-margin weight must be 20")
    if DRM_HO_V15_PROFILE.upload_delay_weight != 10.0:
        raise ValueError("shared upload-delay weight must remain 10")
    if DRM_HO_V15_PROFILE.upload_rate_weight != 5.0:
        raise ValueError("v15 DRM-HO upload-rate weight must be 5")
    if CAPUD_PPO_V15_PROFILE.capud_exploration_mode != "scheduled_physical":
        raise ValueError(
            "v15 CAPUD must use TD3-matched scheduled physical exploration"
        )
    if CAPUD_PPO_V15_PROFILE.exploration_strategy != "scheduled_adaptive":
        raise ValueError(
            "v15 CAPUD must use scheduled_adaptive exploration"
        )
    if (
        CAPUD_PPO_V15_PROFILE.exploration_angle_start_rad != 0.35
        or CAPUD_PPO_V15_PROFILE.exploration_angle_end_rad != 0.15
        or CAPUD_PPO_V15_PROFILE.exploration_speed_start_mps != 1.5
        or CAPUD_PPO_V15_PROFILE.exploration_speed_end_mps != 0.75
        or CAPUD_PPO_V15_PROFILE.exploration_decay_fraction != 0.65
    ):
        raise ValueError(
            "v15 CAPUD exploration schedule must match TD3 baselines"
        )
    if CAPUD_PPO_V15_PROFILE.state_dim != 7:
        raise ValueError("v15 CAPUD continuous state must be 7-dimensional")
    if CAPUD_PPO_V15_PROFILE.g2a_bs_control:
        raise ValueError(
            "v15 CAPUD must not learn a discrete G2A BS action"
        )
    if CAPUD_PPO_V15_PROFILE.capud_conditional_reward:
        raise ValueError(
            "v15 CAPUD must disable method-specific conditional reward terms"
        )
    if CAPUD_PPO_V15_PROFILE.capud_paper_exploration_gate:
        raise ValueError(
            "v15 CAPUD scheduled exploration must not stack the legacy "
            "paper gate"
        )
    if CAPUD_PPO_V15_PROFILE.capud_paper_core_version != (
        "capud-p3-continuous-shared-reward-td3-exploration-v6"
    ):
        raise ValueError("v15 CAPUD paper-core provenance drifted")
    if CAPUD_PPO_V15_PROFILE.capud_auxiliary_reward_scale != 0.01:
        raise ValueError("v15 CAPUD auxiliary reward must use World scale")
    if CAPUD_PPO_V15_PROFILE.capud_zone_reward_magnitude != 0.0:
        raise ValueError(
            "v15 CAPUD conditional reward must disable legacy zone bonus"
        )
    if CAPUD_PPO_V15_PROFILE.capud_progress_reward_weight != 0.0:
        raise ValueError("v15 CAPUD must not duplicate progress reward")
    if CAPUD_PPO_V15_PROFILE.capud_outage_penalty_weight != 0.0:
        raise ValueError(
            "v15 CAPUD conditional reward must disable duplicate outage bonus"
        )
    if CAPUD_PPO_V15_PROFILE.capud_policy_std_gain != 1.0:
        raise ValueError(
            "v15 CAPUD policy std gain is unused and must be 1"
        )
    if CAPUD_PPO_V15_PROFILE.ppo_entropy_coef != 0.005:
        raise ValueError(
            "v15 hybrid CAPUD entropy coefficient must match paper 0.005"
        )
    if (
        CAPUD_PPO_V15_PROFILE.ppo_initial_log_std_speed != -1.2
        or CAPUD_PPO_V15_PROFILE.ppo_initial_log_std_heading != 0.15
    ):
        raise ValueError("v15 CAPUD initial policy std drifted")
    shared_reward_profiles = (
        DRM_HO_V15_PROFILE,
        EEGA_TD3_V15_PROFILE,
        CAPUD_PPO_V15_PROFILE,
        SA_D3QN_V15_PROFILE,
    )
    for profile in shared_reward_profiles:
        if profile.contiguous_outage_penalty_cap is not None:
            raise ValueError(
                f"{profile.name} must share the uncapped continuous outage penalty"
            )
        if profile.infeasible_penalty != 1000.0:
            raise ValueError(
                f"{profile.name} must share infeasible_penalty=1000"
            )
        if profile.unvisited_point_penalty != 0.0:
            raise ValueError(
                f"{profile.name} must share unvisited_point_penalty=0"
            )
    if SA_D3QN_V15_PROFILE.discrete_action_schema != FINAL_ACTION_SCHEMA:
        raise ValueError(
            "v15 SA-D3QN must use the 8-heading x 4-speed action schema"
        )
    if SA_D3QN_V15_PROFILE.navigation_heading_limit_deg != 30.0:
        raise ValueError("v15 SA-D3QN must restore the v14 30-degree mask")
    if (
        SA_D3QN_V15_PROFILE.epsilon_schedule != "episode"
        or SA_D3QN_V15_PROFILE.epsilon_end != 0.15
        or SA_D3QN_V15_PROFILE.epsilon_decay_fraction != 0.65
    ):
        raise ValueError("v15 SA-D3QN epsilon schedule drifted")
    blind = DRM_HO_V15_A2G_BLIND_PROFILE
    aware = DRM_HO_V15_PROFILE
    if (
        not blind.a2g_blind
        or blind.state_dim != 12
        or blind.variant != "paper_lookahead"
        or blind.map_neighborhood_steps != 5
    ):
        raise ValueError("v15 A2G-blind DRM-HO architecture drifted")
    if (
        blind.a2g_potential_weight != 0.0
        or blind.a2g_upload_margin_weight != 0.0
        or blind.a2g_upload_slowdown_speed_mps != 0.0
        or blind.upload_rate_weight != 0.0
    ):
        raise ValueError("v15 A2G-blind must disable A2G guidance rewards")
    for key in (
        "heading_representation",
        "heading_residual_limit_deg",
        "navigation_speed_floor_mps",
        "exploration_strategy",
        "exploration_angle_start_rad",
        "exploration_angle_end_rad",
        "exploration_speed_start_mps",
        "exploration_speed_end_mps",
        "exploration_decay_fraction",
        "progress_weight",
        "outage_risk_weight",
        "contiguous_outage_weight",
        "upload_delay_weight",
    ):
        if getattr(blind, key) != getattr(aware, key):
            raise ValueError(
                f"v15 A2G-blind drifted from aware profile on {key}"
            )


validate_v15_profiles()
