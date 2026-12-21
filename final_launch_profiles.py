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
    teacher: str = "none"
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
    ]
    if profile.random_heading_residual_init:
        args.append("--random_heading_residual_init")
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
    elif profile.algorithm == "ppo":
        if config.get("method") != "capud_ppo":
            return False
        if config.get("capud_inspired") is not True:
            return False
        if not isinstance(config.get("capud_adaptation"), dict):
            return False
        if config.get("teacher") != "none":
            return False
    else:
        return False
    return True
