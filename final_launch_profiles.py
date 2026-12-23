"""Frozen learner profiles shared by all final E5 launchers."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, replace


PROFILE_VERSION = "e5-official-v14-weighted-no-slowdown-d3qn-8x5"


@dataclass(frozen=True)
class LaunchProfile:
    name: str
    algorithm: str
    a2g_blind: bool
    state_dim: int
    heading_representation: str | None
    heading_residual_limit_deg: float | None
    target_bearing_pretrain_updates: int
    target_bearing_pretrain_samples: int
    target_bearing_anchor_weight: float
    random_heading_residual_init: bool = False
    variant: str = "baseline"
    map_neighborhood_steps: int = 1
    acceptance_radius_m: float = 10.0
    arrival_mode: str = "endpoint"
    navigation_speed_floor_mps: float = 0.0
    navigation_goal_radius_m: float = 10.0
    safe_navigation_pretraining: bool = False
    actor_learning_rate: float = 1e-4
    critic_learning_rate: float = 1e-3
    actor_update_frequency: int = 1
    rollback_on_regression: bool = False
    learning_rate: float | None = None
    navigation_heading_limit_deg: float | None = None
    discrete_action_schema: str | None = None
    teacher: str = "none"
    exploration_strategy: str = "guided"
    exploration_angle_start_rad: float | None = None
    exploration_angle_end_rad: float | None = None
    exploration_speed_start_mps: float | None = None
    exploration_speed_end_mps: float | None = None
    exploration_decay_fraction: float = 0.6
    exploration_stagnation_window: int = 50
    exploration_stagnation_patience: int = 3
    exploration_stagnation_boost: float = 1.5
    exploration_stagnation_max_boost: float = 2.0
    guide_prob: float = 0.0
    guide_min_prob: float = 0.0
    guided_warmup_episodes: int = 0
    bc_weight: float = 0.0
    bc_min_weight: float = 0.0
    bc_decay_episodes: int = 0
    demo_fraction: float = 0.0
    pretrain_demo_episodes: int = 0
    pretrain_updates: int = 0
    n_step: int | None = None
    action_repeat: int | None = None
    epsilon_start: float | None = None
    epsilon_end: float | None = None
    epsilon_decay_steps: int | None = None
    epsilon_schedule: str = "step"
    epsilon_decay_fraction: float = 0.6
    target_bearing_outage_weight: float | None = None
    target_bearing_dagger_iterations: int | None = None
    mapguide_navigation_pretrain_trajectories: int | None = None
    mapguide_navigation_pretrain_updates: int | None = None
    progress_weight: float = 4.0
    outage_risk_weight: float = 20.0
    contiguous_outage_weight: float = 100.0
    a2g_potential_weight: float = 0.0
    a2g_upload_margin_weight: float = 0.0
    a2g_upload_safety_margin_s: float = 2.0
    a2g_upload_slowdown_speed_mps: float = 0.0
    upload_delay_weight: float = 10.0
    upload_rate_weight: float = 0.0
    upload_rate_reference_mb_s: float = 10.0
    contiguous_outage_penalty_cap: float | None = None
    infeasible_penalty: float = 1000.0
    unvisited_point_penalty: float = 0.0
    capud_exploration_mode: str = "legacy_post_sample"
    capud_auxiliary_reward_scale: float = 1.0
    capud_zone_reward_magnitude: float = 0.02
    capud_progress_reward_weight: float = 0.02
    capud_outage_penalty_weight: float = 0.05
    capud_policy_std_gain: float = 1.0
    g2a_bs_control: bool = False
    g2a_bs_count: int = 4
    capud_conditional_reward: bool = False
    capud_paper_exploration_gate: bool = False
    capud_poor_sinr_db: float = 0.0
    capud_good_sinr_db: float = 10.0
    capud_excellent_sinr_db: float = 20.0
    capud_mu_progress: float = 10.0
    capud_mu_handover: float = 1.0
    capud_mu_good_sinr: float = 0.01
    capud_mu_low_sinr: float = 0.1
    capud_paper_core_version: str | None = None
    ppo_entropy_coef: float = 0.01
    ppo_initial_log_std_speed: float = -1.4
    ppo_initial_log_std_heading: float = -1.5
    ppo_log_std_min_speed: float = -5.0
    ppo_log_std_min_heading: float = -5.0


CA_TD3_PROFILE = LaunchProfile(
    name="ca_td3",
    algorithm="td3_bc",
    a2g_blind=False,
    state_dim=14,
    heading_representation="target_bearing_residual",
    heading_residual_limit_deg=30.0,
    target_bearing_pretrain_updates=0,
    target_bearing_pretrain_samples=0,
    target_bearing_anchor_weight=0.0,
    variant="AB",
    map_neighborhood_steps=5,
    navigation_speed_floor_mps=10.0,
    navigation_goal_radius_m=10.0,
    outage_risk_weight=40.0,
    contiguous_outage_weight=200.0,
    a2g_potential_weight=10.0,
    upload_rate_weight=5.0,
)

DRM_HO_PROFILE = replace(
    CA_TD3_PROFILE,
    name="drm_ho_no_lookahead_guidance",
    state_dim=8,
    variant="baseline",
    map_neighborhood_steps=1,
    outage_risk_weight=40.0,
    contiguous_outage_weight=200.0,
    a2g_potential_weight=20.0,
    a2g_upload_margin_weight=100.0,
    a2g_upload_safety_margin_s=2.0,
    a2g_upload_slowdown_speed_mps=0.0,
    upload_rate_weight=10.0,
)

DRM_HO_A2G_BLIND_ABLATION_PROFILE = replace(
    DRM_HO_PROFILE,
    name="drm_ho_a2g_blind_ablation",
    a2g_blind=True,
    state_dim=7,
    a2g_potential_weight=0.0,
    a2g_upload_margin_weight=0.0,
    a2g_upload_slowdown_speed_mps=0.0,
    upload_delay_weight=0.0,
    upload_rate_weight=0.0,
)

EEGA_TD3_PROFILE = LaunchProfile(
    name="eega_td3",
    algorithm="td3",
    a2g_blind=True,
    state_dim=7,
    heading_representation="target_bearing_residual",
    heading_residual_limit_deg=30.0,
    target_bearing_pretrain_updates=0,
    target_bearing_pretrain_samples=0,
    target_bearing_anchor_weight=0.0,
    teacher="none",
    navigation_speed_floor_mps=10.0,
    navigation_goal_radius_m=10.0,
    outage_risk_weight=40.0,
    contiguous_outage_weight=200.0,
    upload_rate_weight=0.0,
)

CAPUD_PPO_PROFILE = LaunchProfile(
    name="capud_ppo",
    algorithm="ppo",
    a2g_blind=True,
    state_dim=7,
    heading_representation="target_bearing_residual",
    heading_residual_limit_deg=30.0,
    target_bearing_pretrain_updates=0,
    target_bearing_pretrain_samples=0,
    target_bearing_anchor_weight=0.0,
    navigation_speed_floor_mps=10.0,
    navigation_goal_radius_m=10.0,
    outage_risk_weight=40.0,
    contiguous_outage_weight=200.0,
    upload_rate_weight=0.0,
)

CAPUD_PPO_E5_PROFILE = replace(
    CAPUD_PPO_PROFILE,
    name="capud_ppo_e5_random_navigation",
    heading_residual_limit_deg=30.0,
    navigation_speed_floor_mps=5.0,
    random_heading_residual_init=True,
)

SA_D3QN_PROFILE = LaunchProfile(
    name="sa_d3qn",
    algorithm="d3qn",
    a2g_blind=True,
    state_dim=7,
    heading_representation=None,
    heading_residual_limit_deg=None,
    target_bearing_pretrain_updates=0,
    target_bearing_pretrain_samples=0,
    target_bearing_anchor_weight=0.0,
    teacher="none",
    n_step=10,
    action_repeat=1,
    epsilon_start=1.0,
    epsilon_end=0.05,
    epsilon_decay_steps=300_000,
    target_bearing_outage_weight=0.0,
    target_bearing_dagger_iterations=0,
    mapguide_navigation_pretrain_trajectories=0,
    mapguide_navigation_pretrain_updates=0,
    learning_rate=1e-4,
    navigation_heading_limit_deg=30.0,
    outage_risk_weight=40.0,
    contiguous_outage_weight=200.0,
    upload_rate_weight=0.0,
)

CA_TD3_REPAIR_PROFILE = replace(
    CA_TD3_PROFILE,
    name="ca_td3_repair",
    state_dim=8,
    variant="baseline",
    map_neighborhood_steps=1,
    heading_residual_limit_deg=30.0,
    target_bearing_anchor_weight=0.0,
    target_bearing_pretrain_updates=0,
    target_bearing_pretrain_samples=0,
    navigation_speed_floor_mps=10.0,
    navigation_goal_radius_m=10.0,
    safe_navigation_pretraining=False,
    a2g_potential_weight=0.0,
    upload_rate_weight=5.0,
    actor_learning_rate=1e-4,
    critic_learning_rate=1e-3,
    actor_update_frequency=1,
    rollback_on_regression=False,
)

CA_TD3_E5_BLIND_PROFILE = replace(
    CA_TD3_REPAIR_PROFILE,
    name="ca_td3_e5_blind",
    a2g_blind=True,
    state_dim=7,
    heading_residual_limit_deg=30.0,
    navigation_speed_floor_mps=5.0,
    random_heading_residual_init=True,
    a2g_potential_weight=0.0,
    upload_rate_weight=0.0,
)

EEGA_TD3_REPAIR_PROFILE = replace(
    EEGA_TD3_PROFILE,
    name="eega_td3_repair",
    heading_residual_limit_deg=30.0,
    target_bearing_anchor_weight=0.0,
    target_bearing_pretrain_updates=0,
    target_bearing_pretrain_samples=0,
    random_heading_residual_init=True,
    navigation_speed_floor_mps=5.0,
    navigation_goal_radius_m=10.0,
    safe_navigation_pretraining=False,
    outage_risk_weight=40.0,
    contiguous_outage_weight=200.0,
    upload_rate_weight=0.0,
    actor_learning_rate=1e-4,
    critic_learning_rate=1e-3,
    actor_update_frequency=1,
    rollback_on_regression=False,
)

SA_D3QN_REPAIR_PROFILE = replace(
    SA_D3QN_PROFILE,
    name="sa_d3qn_repair",
    target_bearing_anchor_weight=0.0,
    navigation_heading_limit_deg=30.0,
    rollback_on_regression=False,
    learning_rate=1e-4,
    outage_risk_weight=40.0,
    contiguous_outage_weight=200.0,
    upload_rate_weight=0.0,
)

PROFILES = {
    profile.name: profile
    for profile in (
        CA_TD3_PROFILE,
        DRM_HO_PROFILE,
        DRM_HO_A2G_BLIND_ABLATION_PROFILE,
        CAPUD_PPO_PROFILE,
        CA_TD3_REPAIR_PROFILE,
        CA_TD3_E5_BLIND_PROFILE,
        CAPUD_PPO_E5_PROFILE,
        EEGA_TD3_REPAIR_PROFILE,
        SA_D3QN_REPAIR_PROFILE,
    )
}
PROFILE_BY_ALGORITHM = {
    profile.algorithm: profile
    for profile in (
        CA_TD3_PROFILE,
        EEGA_TD3_REPAIR_PROFILE,
        CAPUD_PPO_PROFILE,
        SA_D3QN_REPAIR_PROFILE,
    )
}


def _number(value: int | float) -> str:
    return f"{value:g}"


def _close(value, expected) -> bool:
    try:
        return math.isclose(
            float(value),
            float(expected),
            rel_tol=0.0,
            abs_tol=1e-12,
        )
    except (TypeError, ValueError):
        return False


def get_profile(name: str) -> LaunchProfile:
    try:
        return PROFILES[str(name)]
    except KeyError as exc:
        raise ValueError(f"unknown final launch profile: {name!r}") from exc


def get_profile_for_algorithm(algorithm: str) -> LaunchProfile:
    try:
        return PROFILE_BY_ALGORITHM[str(algorithm)]
    except KeyError as exc:
        raise ValueError(
            f"algorithm {algorithm!r} has no final E5 launch profile"
        ) from exc


def get_profile_for_run_config(config: dict) -> LaunchProfile:
    matches = [
        profile
        for profile in PROFILES.values()
        if profile.algorithm == config.get("algorithm")
        and run_config_matches_profile(config, profile)
    ]
    if len(matches) != 1:
        raise ValueError(
            "run_config must match exactly one frozen launch profile; "
            f"matched {[profile.name for profile in matches]}"
        )
    return matches[0]


def profile_metadata(profile: LaunchProfile | str) -> dict:
    if isinstance(profile, str):
        profile = get_profile(profile)
    return {
        "version": PROFILE_VERSION,
        **asdict(profile),
    }


def navigation_cli_args(profile: LaunchProfile | str) -> list[str]:
    """Return learner-independent navigation arguments accepted by all trainers."""
    if isinstance(profile, str):
        profile = get_profile(profile)
    args: list[str] = []
    if profile.heading_representation is not None:
        args.extend(
            ["--heading_representation", profile.heading_representation]
        )
        if profile.heading_residual_limit_deg is not None:
            args.extend(
                [
                    "--heading_residual_limit_deg",
                    _number(profile.heading_residual_limit_deg),
                ]
            )
    args.extend(
        [
            "--target_bearing_pretrain_updates",
            str(profile.target_bearing_pretrain_updates),
            "--target_bearing_pretrain_samples",
            str(profile.target_bearing_pretrain_samples),
            "--target_bearing_anchor_weight",
            _number(profile.target_bearing_anchor_weight),
            "--acceptance_radius_m",
            _number(profile.acceptance_radius_m),
            "--arrival_mode",
            profile.arrival_mode,
        ]
    )
    if profile.navigation_speed_floor_mps > 0.0:
        args.extend(
            [
                "--navigation_speed_floor_mps",
                _number(profile.navigation_speed_floor_mps),
                "--navigation_goal_radius_m",
                _number(profile.navigation_goal_radius_m),
            ]
        )
    if (
        profile.a2g_upload_margin_weight > 0.0
        and profile.a2g_upload_slowdown_speed_mps > 0.0
    ):
        args.extend(
            [
                "--a2g_upload_slowdown_speed_mps",
                _number(profile.a2g_upload_slowdown_speed_mps),
            ]
        )
    return args


def reward_cli_args(profile: LaunchProfile | str) -> list[str]:
    if isinstance(profile, str):
        profile = get_profile(profile)
    return [
        "--progress_weight",
        _number(profile.progress_weight),
        "--outage_risk_weight",
        _number(profile.outage_risk_weight),
        "--contiguous_outage_weight",
        _number(profile.contiguous_outage_weight),
        "--a2g_potential_weight",
        _number(profile.a2g_potential_weight),
        "--a2g_upload_margin_weight",
        _number(profile.a2g_upload_margin_weight),
        "--a2g_upload_safety_margin_s",
        _number(profile.a2g_upload_safety_margin_s),
        "--upload_delay_weight",
        _number(profile.upload_delay_weight),
        "--upload_rate_weight",
        _number(profile.upload_rate_weight),
        "--upload_rate_reference_mb_s",
        _number(profile.upload_rate_reference_mb_s),
    ]


def sinr_behavior_cli_args(profile: LaunchProfile | str) -> list[str]:
    """Return Train_SINR teacher/BC arguments for CA-TD3 or EEGA+TD3."""
    if isinstance(profile, str):
        profile = get_profile(profile)
    if profile.algorithm not in ("td3", "td3_bc"):
        raise ValueError(f"{profile.name} is not a Train_SINR profile")
    args = [
        "--exploration_strategy",
        profile.exploration_strategy,
        "--algorithm",
        profile.algorithm,
        "--teacher",
        profile.teacher,
        "--guide_prob",
        _number(profile.guide_prob),
        "--guide_min_prob",
        _number(profile.guide_min_prob),
        "--guided_warmup_episodes",
        str(profile.guided_warmup_episodes),
        "--bc_weight",
        _number(profile.bc_weight),
        "--bc_min_weight",
        _number(profile.bc_min_weight),
        "--bc_decay_episodes",
        str(profile.bc_decay_episodes),
        "--demo_fraction",
        _number(profile.demo_fraction),
        "--actor_learning_rate",
        _number(profile.actor_learning_rate),
        "--critic_learning_rate",
        _number(profile.critic_learning_rate),
        "--actor_update_frequency",
        str(profile.actor_update_frequency),
        "--variant",
        profile.variant,
        "--map_neighborhood_steps",
        str(profile.map_neighborhood_steps),
    ]
    if profile.safe_navigation_pretraining:
        args.append("--safe_navigation_pretraining")
    if profile.rollback_on_regression:
        args.append("--rollback_on_regression")
    if profile.random_heading_residual_init:
        args.append("--random_heading_residual_init")
    if profile.exploration_angle_start_rad is not None:
        args.extend(
            [
                "--exploration_angle_start_rad",
                _number(profile.exploration_angle_start_rad),
            ]
        )
    if profile.exploration_angle_end_rad is not None:
        args.extend(
            [
                "--exploration_angle_end_rad",
                _number(profile.exploration_angle_end_rad),
            ]
        )
    if profile.exploration_speed_start_mps is not None:
        args.extend(
            [
                "--exploration_speed_start_mps",
                _number(profile.exploration_speed_start_mps),
            ]
        )
    if profile.exploration_speed_end_mps is not None:
        args.extend(
            [
                "--exploration_speed_end_mps",
                _number(profile.exploration_speed_end_mps),
            ]
        )
    if not _close(profile.exploration_decay_fraction, 0.6):
        args.extend(
            [
                "--exploration_decay_fraction",
                _number(profile.exploration_decay_fraction),
            ]
        )
    if profile.exploration_stagnation_window != 50:
        args.extend(
            [
                "--exploration_stagnation_window",
                str(profile.exploration_stagnation_window),
            ]
        )
    if profile.exploration_stagnation_patience != 3:
        args.extend(
            [
                "--exploration_stagnation_patience",
                str(profile.exploration_stagnation_patience),
            ]
        )
    if not _close(profile.exploration_stagnation_boost, 1.5):
        args.extend(
            [
                "--exploration_stagnation_boost",
                _number(profile.exploration_stagnation_boost),
            ]
        )
    if not _close(profile.exploration_stagnation_max_boost, 2.0):
        args.extend(
            [
                "--exploration_stagnation_max_boost",
                _number(profile.exploration_stagnation_max_boost),
            ]
        )
    return args


def d3qn_behavior_cli_args(
    profile: LaunchProfile | str = SA_D3QN_REPAIR_PROFILE,
) -> list[str]:
    if isinstance(profile, str):
        profile = get_profile(profile)
    if profile.algorithm != "d3qn":
        raise ValueError(f"{profile.name} is not a D3QN profile")
    args = [
        "--teacher",
        profile.teacher,
        "--pretrain_demo_episodes",
        str(profile.pretrain_demo_episodes),
        "--pretrain_updates",
        str(profile.pretrain_updates),
        "--n_step",
        str(profile.n_step),
        "--action_repeat",
        str(profile.action_repeat),
        "--epsilon_start",
        _number(profile.epsilon_start),
        "--epsilon_end",
        _number(profile.epsilon_end),
        "--epsilon_decay_steps",
        str(profile.epsilon_decay_steps),
        "--epsilon_schedule",
        profile.epsilon_schedule,
        "--epsilon_decay_fraction",
        _number(profile.epsilon_decay_fraction),
        "--target_bearing_outage_weight",
        _number(profile.target_bearing_outage_weight),
        "--target_bearing_dagger_iterations",
        str(profile.target_bearing_dagger_iterations),
        "--target_bearing_dagger_updates",
        "0",
        "--mapguide_navigation_pretrain_trajectories",
        str(profile.mapguide_navigation_pretrain_trajectories),
        "--mapguide_navigation_pretrain_updates",
        str(profile.mapguide_navigation_pretrain_updates),
        "--learning_rate",
        _number(profile.learning_rate),
        "--navigation_heading_limit_deg",
        _number(profile.navigation_heading_limit_deg or 180.0),
    ]
    if profile.rollback_on_regression:
        args.append("--rollback_on_regression")
    return args


def capud_behavior_cli_args(profile: LaunchProfile | str = CAPUD_PPO_PROFILE) -> list[str]:
    if isinstance(profile, str):
        profile = get_profile(profile)
    if profile.algorithm != "ppo":
        raise ValueError(f"{profile.name} is not a CAPUD profile")
    args = [
        "--teacher",
        "none",
        "--variant",
        "baseline",
        "--exploration_strategy",
        profile.exploration_strategy,
    ]
    if profile.random_heading_residual_init:
        args.append("--random_heading_residual_init")
    if profile.capud_exploration_mode != "legacy_post_sample":
        args.extend(
            [
                "--capud_exploration_mode",
                profile.capud_exploration_mode,
            ]
        )
    if not _close(profile.capud_auxiliary_reward_scale, 1.0):
        args.extend(
            [
                "--capud_auxiliary_reward_scale",
                _number(profile.capud_auxiliary_reward_scale),
            ]
        )
    if not _close(profile.capud_zone_reward_magnitude, 0.02):
        args.extend(
            [
                "--capud_zone_reward_magnitude",
                _number(profile.capud_zone_reward_magnitude),
            ]
        )
    if not _close(profile.capud_progress_reward_weight, 0.02):
        args.extend(
            [
                "--capud_progress_reward_weight",
                _number(profile.capud_progress_reward_weight),
            ]
        )
    if not _close(profile.capud_outage_penalty_weight, 0.05):
        args.extend(
            [
                "--capud_outage_penalty_weight",
                _number(profile.capud_outage_penalty_weight),
            ]
        )
    if not _close(profile.capud_policy_std_gain, 1.0):
        args.extend(
            [
                "--capud_policy_std_gain",
                _number(profile.capud_policy_std_gain),
            ]
        )
    if profile.g2a_bs_control:
        args.append("--g2a_bs_control")
    if profile.g2a_bs_count != 4 or profile.g2a_bs_control:
        args.extend(
            ["--g2a_bs_count", str(int(profile.g2a_bs_count))]
        )
    if profile.capud_conditional_reward:
        args.append("--capud_conditional_reward")
    if profile.capud_paper_exploration_gate:
        args.append("--capud_paper_exploration_gate")
    if not _close(profile.capud_poor_sinr_db, 0.0):
        args.extend(
            [
                "--capud_poor_sinr_db",
                _number(profile.capud_poor_sinr_db),
            ]
        )
    if not _close(profile.capud_good_sinr_db, 10.0):
        args.extend(
            [
                "--capud_good_sinr_db",
                _number(profile.capud_good_sinr_db),
            ]
        )
    if not _close(profile.capud_excellent_sinr_db, 20.0):
        args.extend(
            [
                "--capud_excellent_sinr_db",
                _number(profile.capud_excellent_sinr_db),
            ]
        )
    if not _close(profile.capud_mu_progress, 10.0):
        args.extend(
            ["--capud_mu_progress", _number(profile.capud_mu_progress)]
        )
    if not _close(profile.capud_mu_handover, 1.0):
        args.extend(
            ["--capud_mu_handover", _number(profile.capud_mu_handover)]
        )
    if not _close(profile.capud_mu_good_sinr, 0.01):
        args.extend(
            [
                "--capud_mu_good_sinr",
                _number(profile.capud_mu_good_sinr),
            ]
        )
    if not _close(profile.capud_mu_low_sinr, 0.1):
        args.extend(
            ["--capud_mu_low_sinr", _number(profile.capud_mu_low_sinr)]
        )
    if profile.contiguous_outage_penalty_cap is not None:
        args.extend(
            [
                "--contiguous_outage_penalty_cap",
                _number(profile.contiguous_outage_penalty_cap),
            ]
        )
    if not _close(profile.infeasible_penalty, 1000.0):
        args.extend(
            [
                "--infeasible_penalty",
                _number(profile.infeasible_penalty),
            ]
        )
    if profile.unvisited_point_penalty != 0.0:
        args.extend(
            [
                "--unvisited_point_penalty",
                _number(profile.unvisited_point_penalty),
            ]
        )
    if not _close(profile.ppo_entropy_coef, 0.01):
        args.extend(
            [
                "--entropy_coef",
                _number(profile.ppo_entropy_coef),
            ]
        )
    if not _close(profile.ppo_initial_log_std_speed, -1.4):
        args.extend(
            [
                "--initial_log_std_speed",
                _number(profile.ppo_initial_log_std_speed),
            ]
        )
    if not _close(profile.ppo_initial_log_std_heading, -1.5):
        args.extend(
            [
                "--initial_log_std_heading",
                _number(profile.ppo_initial_log_std_heading),
            ]
        )
    if not _close(profile.ppo_log_std_min_speed, -5.0):
        args.extend(
            [
                "--log_std_min_speed",
                _number(profile.ppo_log_std_min_speed),
            ]
        )
    if not _close(profile.ppo_log_std_min_heading, -5.0):
        args.extend(
            [
                "--log_std_min_heading",
                _number(profile.ppo_log_std_min_heading),
            ]
        )
    if profile.exploration_angle_start_rad is not None:
        args.extend(
            [
                "--exploration_angle_start_rad",
                _number(profile.exploration_angle_start_rad),
            ]
        )
    if profile.exploration_angle_end_rad is not None:
        args.extend(
            [
                "--exploration_angle_end_rad",
                _number(profile.exploration_angle_end_rad),
            ]
        )
    if profile.exploration_speed_start_mps is not None:
        args.extend(
            [
                "--exploration_speed_start_mps",
                _number(profile.exploration_speed_start_mps),
            ]
        )
    if profile.exploration_speed_end_mps is not None:
        args.extend(
            [
                "--exploration_speed_end_mps",
                _number(profile.exploration_speed_end_mps),
            ]
        )
    if not _close(profile.exploration_decay_fraction, 0.6):
        args.extend(
            [
                "--exploration_decay_fraction",
                _number(profile.exploration_decay_fraction),
            ]
        )
    if profile.exploration_stagnation_window != 50:
        args.extend(
            [
                "--exploration_stagnation_window",
                str(profile.exploration_stagnation_window),
            ]
        )
    if profile.exploration_stagnation_patience != 3:
        args.extend(
            [
                "--exploration_stagnation_patience",
                str(profile.exploration_stagnation_patience),
            ]
        )
    if not _close(profile.exploration_stagnation_boost, 1.5):
        args.extend(
            [
                "--exploration_stagnation_boost",
                _number(profile.exploration_stagnation_boost),
            ]
        )
    if not _close(profile.exploration_stagnation_max_boost, 2.0):
        args.extend(
            [
                "--exploration_stagnation_max_boost",
                _number(profile.exploration_stagnation_max_boost),
            ]
        )
    return args


def run_config_matches_profile(config: dict, profile: LaunchProfile | str) -> bool:
    if isinstance(profile, str):
        profile = get_profile(profile)
    if config.get("algorithm") != profile.algorithm:
        return False
    if bool(config.get("a2g_blind", False)) != profile.a2g_blind:
        return False
    if int(config.get("state_dim", -1)) != profile.state_dim:
        return False
    if config.get("variant", "baseline") != profile.variant:
        return False
    if (
        int(config.get("map_neighborhood_steps", 1))
        != profile.map_neighborhood_steps
    ):
        return False
    if profile.variant == "paper_lookahead":
        stored_lookahead_enabled = config.get("lookahead_enabled")
        if (
            stored_lookahead_enabled is not None
            and not bool(stored_lookahead_enabled)
        ):
            return False
        if config.get("lookahead_directions") not in (
            None,
            8,
        ):
            return False
        if config.get("lookahead_samples") not in (
            None,
            profile.map_neighborhood_steps,
        ):
            return False
    elif (
        bool(config.get("lookahead_enabled", False))
        or config.get("lookahead_directions") is not None
        or config.get("lookahead_samples") is not None
    ):
        return False
    if not _close(config.get("acceptance_radius_m"), profile.acceptance_radius_m):
        return False
    if config.get("arrival_mode") != profile.arrival_mode:
        return False
    if (
        profile.heading_representation is not None
        and bool(config.get("random_heading_residual_init", False))
        != profile.random_heading_residual_init
    ):
        return False
    if (
        profile.heading_representation is not None
        and config.get("heading_representation") != profile.heading_representation
    ):
        return False
    if (
        profile.heading_residual_limit_deg is not None
        and not _close(
            config.get("heading_residual_limit_deg"),
            profile.heading_residual_limit_deg,
        )
    ):
        return False
    if (
        int(config.get("target_bearing_pretrain_updates", -1))
        != profile.target_bearing_pretrain_updates
    ):
        return False
    if (
        int(config.get("target_bearing_pretrain_samples", -1))
        != profile.target_bearing_pretrain_samples
    ):
        return False
    if not _close(
        config.get("target_bearing_anchor_weight"),
        profile.target_bearing_anchor_weight,
    ):
        return False
    if not _close(
        config.get("navigation_speed_floor_mps", 0.0),
        profile.navigation_speed_floor_mps,
    ):
        return False
    if not _close(
        config.get("navigation_goal_radius_m", profile.acceptance_radius_m),
        profile.navigation_goal_radius_m,
    ):
        return False
    for key in (
        "progress_weight",
        "outage_risk_weight",
        "contiguous_outage_weight",
        "a2g_potential_weight",
        "a2g_upload_margin_weight",
        "a2g_upload_safety_margin_s",
        "a2g_upload_slowdown_speed_mps",
        "upload_delay_weight",
        "upload_rate_weight",
        "upload_rate_reference_mb_s",
    ):
        if not _close(config.get(key), getattr(profile, key)):
            return False

    nested_name = (
        "navigation_pretraining"
        if profile.algorithm == "ppo"
        else "target_bearing_pretraining"
    )
    nested = config.get(nested_name)
    if profile.target_bearing_pretrain_updates > 0:
        if not isinstance(nested, dict):
            return False
        if (
            int(nested.get("updates", -1))
            != profile.target_bearing_pretrain_updates
        ):
            return False
        nested_samples = int(nested.get("samples", -1))
        if profile.safe_navigation_pretraining:
            if nested_samples <= 0:
                return False
        elif nested_samples != profile.target_bearing_pretrain_samples:
            return False
    elif isinstance(nested, dict) and int(nested.get("updates", 0)) != 0:
        return False

    if profile.algorithm in ("td3", "td3_bc"):
        if config.get("teacher") != profile.teacher:
            return False
        for key in (
            "guide_prob",
            "guide_min_prob",
            "bc_weight",
            "bc_min_weight",
            "demo_fraction",
        ):
            if not _close(config.get(key), getattr(profile, key)):
                return False
        for key in ("guided_warmup_episodes", "bc_decay_episodes"):
            if int(config.get(key, -1)) != getattr(profile, key):
                return False
        if bool(config.get("safe_navigation_pretraining", False)) != (
            profile.safe_navigation_pretraining
        ):
            return False
        if bool(config.get("rollback_on_regression", False)) != (
            profile.rollback_on_regression
        ):
            return False
        if (
            config.get("exploration_strategy", "guided")
            != profile.exploration_strategy
        ):
            return False
        for key in (
            "exploration_decay_fraction",
            "exploration_stagnation_boost",
            "exploration_stagnation_max_boost",
        ):
            if not _close(
                config.get(key, getattr(profile, key)),
                getattr(profile, key),
            ):
                return False
        for key in (
            "exploration_stagnation_window",
            "exploration_stagnation_patience",
        ):
            if int(config.get(key, getattr(profile, key))) != getattr(
                profile, key
            ):
                return False
        for key in (
            "exploration_angle_start_rad",
            "exploration_angle_end_rad",
            "exploration_speed_start_mps",
            "exploration_speed_end_mps",
        ):
            expected = getattr(profile, key)
            configured = config.get(key, expected)
            if expected is None:
                if configured is not None:
                    return False
            elif not _close(configured, expected):
                return False
        for key in (
            "actor_learning_rate",
            "critic_learning_rate",
        ):
            if not _close(
                config.get(key, getattr(profile, key)),
                getattr(profile, key),
            ):
                return False
        if int(
            config.get(
                "actor_update_frequency",
                profile.actor_update_frequency,
            )
        ) != (
            profile.actor_update_frequency
        ):
            return False
    elif profile.algorithm == "d3qn":
        if config.get("teacher") != "none":
            return False
        if int(config.get("pretrain_demo_episodes", -1)) != 0:
            return False
        if int(config.get("pretrain_updates", -1)) != 0:
            return False
        if int(config.get("n_step", -1)) != profile.n_step:
            return False
        if int(config.get("action_repeat", -1)) != profile.action_repeat:
            return False
        for key in (
            "epsilon_start",
            "epsilon_end",
            "target_bearing_outage_weight",
        ):
            if not _close(config.get(key), getattr(profile, key)):
                return False
        for key in (
            "epsilon_decay_steps",
            "target_bearing_dagger_iterations",
            "mapguide_navigation_pretrain_trajectories",
            "mapguide_navigation_pretrain_updates",
        ):
            if int(config.get(key, -1)) != getattr(profile, key):
                return False
        if not _close(config.get("learning_rate"), profile.learning_rate):
            return False
        if not _close(
            config.get(
                "navigation_heading_limit_deg",
                profile.navigation_heading_limit_deg,
            ),
            profile.navigation_heading_limit_deg,
        ):
            return False
        if bool(config.get("rollback_on_regression", False)) != (
            profile.rollback_on_regression
        ):
            return False
        if config.get("epsilon_schedule", "step") != profile.epsilon_schedule:
            return False
        if not _close(
            config.get(
                "epsilon_decay_fraction",
                profile.epsilon_decay_fraction,
            ),
            profile.epsilon_decay_fraction,
        ):
            return False
        if (
            profile.discrete_action_schema is not None
            and config.get("action_schema")
            != profile.discrete_action_schema
        ):
            return False
    elif profile.algorithm == "ppo":
        if config.get("method") != "capud_ppo":
            return False
        if config.get("capud_inspired") is not True:
            return False
        if not isinstance(config.get("capud_adaptation"), dict):
            return False
        if config.get("teacher") != "none":
            return False
        for key in (
            "infeasible_penalty",
            "unvisited_point_penalty",
            "capud_auxiliary_reward_scale",
            "capud_zone_reward_magnitude",
            "capud_progress_reward_weight",
            "capud_outage_penalty_weight",
            "capud_policy_std_gain",
            "capud_poor_sinr_db",
            "capud_good_sinr_db",
            "capud_excellent_sinr_db",
            "capud_mu_progress",
            "capud_mu_handover",
            "capud_mu_good_sinr",
            "capud_mu_low_sinr",
            "ppo_entropy_coef",
            "ppo_initial_log_std_speed",
            "ppo_initial_log_std_heading",
            "ppo_log_std_min_speed",
            "ppo_log_std_min_heading",
        ):
            config_key = (
                "entropy_coef"
                if key == "ppo_entropy_coef"
                else "initial_log_std_speed"
                if key == "ppo_initial_log_std_speed"
                else "initial_log_std_heading"
                if key == "ppo_initial_log_std_heading"
                else "log_std_min_speed"
                if key == "ppo_log_std_min_speed"
                else "log_std_min_heading"
                if key == "ppo_log_std_min_heading"
                else key
            )
            if not _close(
                config.get(config_key, getattr(profile, key)),
                getattr(profile, key),
            ):
                return False
        if (
            config.get(
                "capud_exploration_mode",
                "legacy_post_sample",
            )
            != profile.capud_exploration_mode
        ):
            return False
        if (
            config.get("exploration_strategy", "guided")
            != profile.exploration_strategy
        ):
            return False
        for key in (
            "exploration_angle_start_rad",
            "exploration_angle_end_rad",
            "exploration_speed_start_mps",
            "exploration_speed_end_mps",
        ):
            expected = getattr(profile, key)
            configured = config.get(key)
            if expected is None:
                if configured is not None:
                    return False
            elif not _close(configured, expected):
                return False
        for key in (
            "exploration_decay_fraction",
            "exploration_stagnation_boost",
            "exploration_stagnation_max_boost",
        ):
            if not _close(
                config.get(key, getattr(profile, key)),
                getattr(profile, key),
            ):
                return False
        for key in (
            "exploration_stagnation_window",
            "exploration_stagnation_patience",
        ):
            if int(config.get(key, getattr(profile, key))) != int(
                getattr(profile, key)
            ):
                return False
        if (
            bool(config.get("g2a_bs_control", False))
            != profile.g2a_bs_control
        ):
            return False
        if int(config.get("g2a_bs_count", 4)) != int(
            profile.g2a_bs_count
        ):
            return False
        if (
            bool(config.get("capud_conditional_reward", False))
            != profile.capud_conditional_reward
        ):
            return False
        if (
            bool(
                config.get(
                    "capud_paper_exploration_gate",
                    False,
                )
            )
            != profile.capud_paper_exploration_gate
        ):
            return False
        if (
            config.get("capud_paper_core_version")
            != profile.capud_paper_core_version
        ):
            return False
        configured_cap = config.get(
            "contiguous_outage_penalty_cap",
            profile.contiguous_outage_penalty_cap,
        )
        if profile.contiguous_outage_penalty_cap is None:
            if configured_cap is not None:
                return False
        elif not _close(
            configured_cap,
            profile.contiguous_outage_penalty_cap,
        ):
            return False
    else:
        return False
    return True
