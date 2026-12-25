"""Train the P3-adapted CAPUD-inspired PPO actor on final-v6.

The runner deliberately keeps CAPUD outside the existing PPO entrypoint.  It
uses the frozen paper protocol, never enables MapGuide, and records enough
provenance to distinguish this adaptation from both ordinary PPO and a literal
reimplementation of the source paper.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from torch.utils.tensorboard import SummaryWriter

from PPO import PPOAgent
from World import World
from capud_ppo import (
    CAPUDAdaptationConfig,
    CAPUDPPOAgent,
    communication_auxiliary_reward,
    compute_gae,
)
from exploration import StagnationBoost, exploration_scales
from final_sequences import g2a_aware_tsp_final
from evaluate_policy import (
    A2G_BLIND_STATE_SCHEMA,
    CAPUD_HYBRID_BS_A2G_BLIND_STATE_SCHEMA,
    _build_world,
    load_run_context,
    rollout,
    selection_key,
)
from mission_preflight import run_preflight
from navigation_pretraining import make_target_bearing_dataset
from simulation_protocol import PROTOCOL
from simulation_protocol_v16_config import (
    PROTOCOL_VERSION as ICC_POSITIVE_PROGRESS_PROTOCOL_VERSION,
)
from training_config import build_output_paths
from training_reward import (
    apply_training_reward_shaping,
    reward_config_from_args,
)


ROOT = Path(__file__).resolve().parent
FINAL_G2A_AWARE_TSP_ORDERS = {
    level: tuple(g2a_aware_tsp_final(level)[0])
    for level in ("low", "medium", "high")
}
METHOD = "capud_ppo"
METHOD_DISPLAY_NAME = "G2A-aware TSP + CAPUD-inspired PPO (P3 adapted)"


def create_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--protocol_mode",
        choices=("final",),
        default="final",
    )
    parser.add_argument(
        "--data_level",
        choices=("low", "medium", "high"),
        default="low",
    )
    parser.add_argument("--episodes", type=int, default=PROTOCOL.training_episodes)
    parser.add_argument("--total_steps", type=int, default=PROTOCOL.horizon_steps)
    parser.add_argument(
        "--outage_max_s",
        type=float,
        default=PROTOCOL.outage_budget_s,
    )
    parser.add_argument(
        "--qos_enforcement",
        choices=("continue",),
        default="continue",
    )
    parser.add_argument("--seed", type=int, default=PROTOCOL.training_seed)
    parser.add_argument("--eval_interval", type=int, default=25)
    parser.add_argument("--gamma", type=float, default=PROTOCOL.gamma)
    parser.add_argument(
        "--order",
        default=None,
        help="Optional frozen G2A-aware TSP permutation; the default is the exact G2A order.",
    )
    parser.add_argument(
        "--output_root",
        default=str(ROOT / "journal_results" / "final-v6" / "E1" / METHOD),
    )
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda", "mps"),
        default="cpu",
    )
    parser.add_argument("--teacher", choices=("none",), default="none")
    parser.add_argument(
        "--variant",
        choices=("baseline",),
        default="baseline",
    )
    parser.add_argument(
        "--uav_h",
        type=float,
        default=PROTOCOL.uav_altitude_m / 100.0,
    )
    parser.add_argument(
        "--outage_probability_threshold",
        type=float,
        default=PROTOCOL.outage_probability_threshold,
    )
    parser.add_argument("--objective_w1", type=float, default=0.5)
    parser.add_argument("--objective_w2", type=float, default=0.5)
    parser.add_argument("--progress_weight", type=float, default=4.0)
    parser.add_argument("--outage_risk_weight", type=float, default=20.0)
    parser.add_argument("--contiguous_outage_weight", type=float, default=0.0)
    parser.add_argument(
        "--contiguous_outage_penalty_cap",
        type=float,
        default=None,
        help="Optional upper cap on normalized contiguous-outage usage in dense shaping.",
    )
    parser.add_argument(
        "--infeasible_penalty",
        type=float,
        default=World.INFEASIBLE_PENALTY,
    )
    parser.add_argument(
        "--unvisited_point_penalty",
        type=float,
        default=0.0,
        help="Effective reward penalty per unvisited point after early termination.",
    )
    parser.add_argument("--a2g_potential_weight", type=float, default=0.0)
    parser.add_argument("--a2g_upload_margin_weight", type=float, default=0.0)
    parser.add_argument("--a2g_upload_safety_margin_s", type=float, default=2.0)
    parser.add_argument("--a2g_upload_slowdown_speed_mps", type=float, default=0.0)
    parser.add_argument("--upload_delay_weight", type=float, default=10.0)
    parser.add_argument("--upload_rate_weight", type=float, default=5.0)
    parser.add_argument(
        "--upload_rate_reference_mb_s",
        type=float,
        default=10.0,
    )
    parser.add_argument(
        "--capud_exploration_mode",
        choices=(
            "legacy_post_sample",
            "policy_std",
            "scheduled_physical",
        ),
        default="legacy_post_sample",
    )
    parser.add_argument(
        "--capud_auxiliary_reward_scale",
        type=float,
        default=1.0,
    )
    parser.add_argument(
        "--capud_zone_reward_magnitude",
        type=float,
        default=0.02,
    )
    parser.add_argument(
        "--capud_progress_reward_weight",
        type=float,
        default=0.02,
    )
    parser.add_argument(
        "--capud_outage_penalty_weight",
        type=float,
        default=0.05,
    )
    parser.add_argument(
        "--capud_policy_std_gain",
        type=float,
        default=1.0,
    )
    parser.add_argument(
        "--g2a_bs_control",
        action="store_true",
        help="learn a discrete G2A base-station action with the continuous action",
    )
    parser.add_argument(
        "--g2a_bs_count",
        type=int,
        default=4,
    )
    parser.add_argument(
        "--capud_conditional_reward",
        action="store_true",
        help="use CAPUD's SINR-conditioned branches and low-SINR progress gate",
    )
    parser.add_argument(
        "--capud_paper_exploration_gate",
        action="store_true",
        help="use CAPUD's calibrated binary SINR-aware exploration gate",
    )
    parser.add_argument("--capud_poor_sinr_db", type=float, default=0.0)
    parser.add_argument("--capud_good_sinr_db", type=float, default=10.0)
    parser.add_argument("--capud_excellent_sinr_db", type=float, default=20.0)
    parser.add_argument("--capud_mu_progress", type=float, default=10.0)
    parser.add_argument("--capud_mu_handover", type=float, default=1.0)
    parser.add_argument("--capud_mu_good_sinr", type=float, default=0.01)
    parser.add_argument("--capud_mu_low_sinr", type=float, default=0.1)
    parser.add_argument(
        "--exploration_strategy",
        choices=("guided", "scheduled_adaptive"),
        default="guided",
    )
    parser.add_argument("--exploration_angle_start_rad", type=float, default=None)
    parser.add_argument("--exploration_angle_end_rad", type=float, default=None)
    parser.add_argument("--exploration_speed_start_mps", type=float, default=None)
    parser.add_argument("--exploration_speed_end_mps", type=float, default=None)
    parser.add_argument("--exploration_decay_fraction", type=float, default=0.6)
    parser.add_argument("--exploration_stagnation_window", type=int, default=50)
    parser.add_argument("--exploration_stagnation_patience", type=int, default=3)
    parser.add_argument("--exploration_stagnation_boost", type=float, default=1.5)
    parser.add_argument("--exploration_stagnation_max_boost", type=float, default=2.0)
    parser.add_argument(
        "--heading_representation",
        choices=("absolute", "target_bearing_residual"),
        default="absolute",
        help="Actor-internal heading representation; emitted actions stay absolute",
    )
    parser.add_argument(
        "--heading_residual_limit_deg",
        type=float,
        default=30.0,
    )
    parser.add_argument(
        "--random_heading_residual_init",
        action="store_true",
        help="use random instead of zero initialization for the heading residual head",
    )
    parser.add_argument(
        "--navigation_speed_floor_mps",
        type=float,
        default=0.0,
    )
    parser.add_argument(
        "--navigation_goal_radius_m",
        type=float,
        default=10.0,
    )
    parser.add_argument(
        "--target_bearing_pretrain_updates",
        type=int,
        default=0,
    )
    parser.add_argument(
        "--target_bearing_pretrain_samples",
        type=int,
        default=40000,
    )
    parser.add_argument(
        "--target_bearing_anchor_weight",
        type=float,
        default=1.0,
    )
    parser.add_argument(
        "--acceptance_radius_m",
        type=float,
        default=10.0,
    )
    parser.add_argument(
        "--arrival_mode",
        choices=("segment", "endpoint"),
        default="endpoint",
    )
    parser.add_argument("--net_width", type=int, default=256)
    parser.add_argument("--learning_rate", type=float, default=3e-4)
    parser.add_argument("--critic_learning_rate", type=float, default=1e-3)
    parser.add_argument("--n_steps", type=int, default=1024)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--update_epochs", type=int, default=10)
    parser.add_argument("--gae_lambda", type=float, default=0.95)
    parser.add_argument("--clip_ratio", type=float, default=0.2)
    parser.add_argument("--entropy_coef", type=float, default=0.01)
    parser.add_argument("--initial_log_std_speed", type=float, default=-1.4)
    parser.add_argument("--initial_log_std_heading", type=float, default=-1.5)
    parser.add_argument("--log_std_min_speed", type=float, default=-5.0)
    parser.add_argument("--log_std_min_heading", type=float, default=-5.0)
    parser.add_argument("--value_coef", type=float, default=0.5)
    parser.add_argument("--max_grad_norm", type=float, default=0.5)
    parser.add_argument("--checkpoint_interval", type=int, default=50)
    parser.add_argument("--preflight_only", action="store_true")
    parser.add_argument("--allow_preflight_failure", action="store_true")
    return parser


def capud_config_from_args(args) -> CAPUDAdaptationConfig:
    magnitude = float(
        getattr(args, "capud_zone_reward_magnitude", 0.02)
    )
    return CAPUDAdaptationConfig(
        exploration_angle_start_rad=float(
            0.35
            if getattr(args, "exploration_angle_start_rad", None) is None
            else args.exploration_angle_start_rad
        ),
        exploration_angle_end_rad=float(
            0.15
            if getattr(args, "exploration_angle_end_rad", None) is None
            else args.exploration_angle_end_rad
        ),
        exploration_speed_start_mps=float(
            1.5
            if getattr(args, "exploration_speed_start_mps", None) is None
            else args.exploration_speed_start_mps
        ),
        exploration_speed_end_mps=float(
            0.75
            if getattr(args, "exploration_speed_end_mps", None) is None
            else args.exploration_speed_end_mps
        ),
        exploration_decay_fraction=float(
            getattr(args, "exploration_decay_fraction", 0.65)
        ),
        exploration_stagnation_window=int(
            getattr(args, "exploration_stagnation_window", 50)
        ),
        exploration_stagnation_patience=int(
            getattr(args, "exploration_stagnation_patience", 3)
        ),
        exploration_stagnation_boost=float(
            getattr(args, "exploration_stagnation_boost", 1.5)
        ),
        exploration_stagnation_max_boost=float(
            getattr(args, "exploration_stagnation_max_boost", 2.0)
        ),
        zone_rewards=(-magnitude, 0.0, magnitude),
        progress_reward_weight=float(
            getattr(args, "capud_progress_reward_weight", 0.02)
        ),
        outage_penalty_weight=float(
            getattr(args, "capud_outage_penalty_weight", 0.05)
        ),
        reward_scale=float(
            getattr(args, "capud_auxiliary_reward_scale", 1.0)
        ),
        exploration_mode=str(
            getattr(
                args,
                "capud_exploration_mode",
                "legacy_post_sample",
            )
        ),
        policy_std_gain=float(
            getattr(args, "capud_policy_std_gain", 1.0)
        ),
        poor_sinr_db=float(
            getattr(args, "capud_poor_sinr_db", 0.0)
        ),
        good_sinr_db=float(
            getattr(args, "capud_good_sinr_db", 10.0)
        ),
        excellent_sinr_db=float(
            getattr(args, "capud_excellent_sinr_db", 20.0)
        ),
        paper_exploration_gate=bool(
            getattr(args, "capud_paper_exploration_gate", False)
        ),
        conditional_reward=bool(
            getattr(args, "capud_conditional_reward", False)
        ),
        mu_progress=float(
            getattr(args, "capud_mu_progress", 10.0)
        ),
        mu_handover=float(
            getattr(args, "capud_mu_handover", 1.0)
        ),
        mu_good_sinr=float(
            getattr(args, "capud_mu_good_sinr", 0.01)
        ),
        mu_low_sinr=float(
            getattr(args, "capud_mu_low_sinr", 0.1)
        ),
        hybrid_association=bool(
            getattr(args, "g2a_bs_control", False)
        ),
        bs_count=int(
            getattr(args, "g2a_bs_count", 4)
        ),
    )


def build_order(args) -> tuple[list[int], dict[str, object]]:
    expected = FINAL_G2A_AWARE_TSP_ORDERS[args.data_level]
    if args.order is None or not str(args.order).strip():
        values = list(expected)
    else:
        values = [
            int(value.strip())
            for value in str(args.order).split(",")
            if value.strip()
        ]
    if sorted(values) != list(range(1, 9)):
        raise ValueError("final CAPUD order must be an 8-point permutation")
    if tuple(values) != expected:
        raise ValueError(
            f"final CAPUD runner requires the frozen {args.data_level} "
            "G2A-aware TSP "
            f"order {list(expected)}, got {values}"
        )
    return values, {
        "method": "exact G2A-aware TSP",
        "source": "frozen final sequence",
        "level": args.data_level,
        "uses_g2a": True,
        "uses_a2g": False,
        "uses_payloads": True,
        "exact": True,
    }


def _validate_required_cli(args) -> None:
    if args.protocol_mode != "final":
        raise ValueError("CAPUD runner supports protocol_mode='final' only")
    if args.teacher != "none":
        raise ValueError("CAPUD final runner forbids every MapGuide teacher")
    if args.qos_enforcement != "continue":
        raise ValueError("final CAPUD requires qos_enforcement='continue'")
    if args.episodes <= 0:
        raise ValueError("episodes must be positive")
    if args.eval_interval <= 0 or args.checkpoint_interval <= 0:
        raise ValueError("evaluation and checkpoint intervals must be positive")
    if args.n_steps <= 0 or args.batch_size <= 0 or args.update_epochs <= 0:
        raise ValueError("PPO rollout and update sizes must be positive")
    if args.net_width <= 0:
        raise ValueError("net_width must be positive")
    if not all(
        math.isfinite(float(value)) and float(value) > 0.0
        for value in (args.learning_rate, args.critic_learning_rate)
    ):
        raise ValueError("learning rates must be positive and finite")
    if args.total_steps != PROTOCOL.horizon_steps:
        raise ValueError(
            f"final CAPUD requires total_steps={PROTOCOL.horizon_steps}"
        )
    if not math.isclose(float(args.outage_max_s), PROTOCOL.outage_budget_s):
        raise ValueError(
            f"final CAPUD requires outage_max_s={PROTOCOL.outage_budget_s}"
        )
    if args.seed != PROTOCOL.training_seed:
        raise ValueError(
            f"final CAPUD requires seed={PROTOCOL.training_seed}"
        )
    if not math.isclose(float(args.gamma), PROTOCOL.gamma):
        raise ValueError(f"final CAPUD requires gamma={PROTOCOL.gamma}")
    if not math.isclose(
        float(args.uav_h), PROTOCOL.uav_altitude_m / 100.0
    ):
        raise ValueError("CAPUD UAV height differs from the frozen protocol")
    if not math.isclose(
        float(args.outage_probability_threshold),
        PROTOCOL.outage_probability_threshold,
    ):
        raise ValueError("CAPUD outage threshold differs from the frozen protocol")
    if not (
        math.isclose(float(args.objective_w1), 0.5)
        and math.isclose(float(args.objective_w2), 0.5)
    ):
        raise ValueError("CAPUD final runner requires balanced objective weights")
    if getattr(args, "variant", "baseline") != "baseline":
        raise ValueError("CAPUD final runner requires variant baseline")
    if bool(getattr(args, "g2a_bs_control", False)):
        if (
            args.heading_representation
            != "target_bearing_residual"
        ):
            raise ValueError(
                "hybrid G2A BS control requires residual heading"
            )
        if int(args.g2a_bs_count) != World.G2A_BS_STATE_DIM:
            raise ValueError(
                "hybrid G2A BS control requires exactly 4 BS sites"
            )
    if not 0.0 < float(args.heading_residual_limit_deg) <= 180.0:
        raise ValueError("heading residual limit must be in (0, 180]")
    if not (
        0.0
        <= float(args.navigation_speed_floor_mps)
        <= PROTOCOL.speed_max_mps
    ):
        raise ValueError(
            "navigation_speed_floor_mps must be in [0, max speed]"
        )
    if float(args.navigation_goal_radius_m) <= 0.0:
        raise ValueError("navigation_goal_radius_m must be positive")
    if int(args.target_bearing_pretrain_updates) < 0:
        raise ValueError("target-bearing pretraining updates must be non-negative")
    if (
        bool(getattr(args, "g2a_bs_control", False))
        and int(args.target_bearing_pretrain_updates) > 0
    ):
        raise ValueError(
            "hybrid CAPUD cannot use continuous-only navigation pretraining"
        )
    if (
        int(args.target_bearing_pretrain_updates) > 0
        and args.heading_representation != "target_bearing_residual"
    ):
        raise ValueError(
            "target-bearing pretraining requires residual heading"
        )
    if float(args.target_bearing_anchor_weight) < 0.0:
        raise ValueError("target-bearing anchor weight must be non-negative")
    if (
        getattr(args, "contiguous_outage_penalty_cap", None) is not None
        and float(args.contiguous_outage_penalty_cap) <= 0.0
    ):
        raise ValueError(
            "contiguous_outage_penalty_cap must be positive when set"
        )
    for name in (
        "infeasible_penalty",
        "unvisited_point_penalty",
        "capud_auxiliary_reward_scale",
        "capud_zone_reward_magnitude",
        "capud_progress_reward_weight",
        "capud_outage_penalty_weight",
        "capud_policy_std_gain",
        "capud_mu_progress",
        "capud_mu_handover",
        "capud_mu_good_sinr",
        "capud_mu_low_sinr",
    ):
        value = getattr(args, name, 0.0)
        if not math.isfinite(float(value)) or float(value) < 0.0:
            raise ValueError(f"{name} must be finite and non-negative")
    capud_config_from_args(args).validate()
    if (
        args.capud_exploration_mode == "scheduled_physical"
        and args.exploration_strategy != "scheduled_adaptive"
    ):
        raise ValueError(
            "scheduled_physical CAPUD requires "
            "exploration_strategy='scheduled_adaptive'"
        )
    initial_log_std = (
        float(args.initial_log_std_speed),
        float(args.initial_log_std_heading),
    )
    log_std_min = (
        float(args.log_std_min_speed),
        float(args.log_std_min_heading),
    )
    if any(value < -5.0 or value > 1.0 for value in initial_log_std):
        raise ValueError("initial log_std values must be in [-5, 1]")
    if any(
        minimum < -5.0 or minimum > initial
        for minimum, initial in zip(log_std_min, initial_log_std)
    ):
        raise ValueError(
            "log_std minima must be no larger than initial values"
        )


def _final_map_hashes() -> dict[str, str]:
    directory = Path(PROTOCOL.map_directory)
    return {
        name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
        for name in ("RadioMap_G2A.npz", "RadioMap_A2G.npz")
    }


def _g2a_best_sector_sinr_quantiles() -> dict[str, float]:
    path = Path(PROTOCOL.map_directory) / "RadioMap_G2A.npz"
    with np.load(path) as payload:
        sector_sinr = np.asarray(
            payload["sector_sinr_lower_bound_linear"],
            dtype=float,
        )
        selected = np.asarray(
            payload["selected_sector"],
            dtype=int,
        )
    best_linear = np.take_along_axis(
        sector_sinr,
        selected[..., None],
        axis=2,
    )[..., 0]
    best_db = 10.0 * np.log10(np.maximum(best_linear, 1e-15))
    return {
        "p50_db": float(np.percentile(best_db, 50.0)),
        "p90_db": float(np.percentile(best_db, 90.0)),
        "fraction_ge_0_db": float(np.mean(best_db >= 0.0)),
        "fraction_ge_4p5_db": float(np.mean(best_db >= 4.5)),
        "fraction_ge_16p3_db": float(np.mean(best_db >= 16.3)),
    }


def make_world(args, order, payloads) -> World:
    world = World(
        length=PROTOCOL.world_length,
        width=PROTOCOL.world_length,
        uav_num=1,
        dist_max=PROTOCOL.world_speed_max,
        delta_t=PROTOCOL.delta_t_s,
        t=int(args.total_steps),
        uav_h=float(args.uav_h),
        data_size=300,
        data_sizes=payloads,
        outage_max_s=float(args.outage_max_s),
        state_outage_max_s=float(args.outage_max_s),
        ini_loc=PROTOCOL.start_world,
        end_loc=PROTOCOL.end_world,
        users_name=str(ROOT / "results" / "datas" / "Users_8.txt"),
        BS_loc=PROTOCOL.gbs_world,
        traverse_sequence=list(order),
        variant=args.variant,
        a2g_blind=True,
        g2a_bs_control=bool(
            getattr(args, "g2a_bs_control", False)
        ),
        objective_w1=float(args.objective_w1),
        objective_w2=float(args.objective_w2),
        outage_probability_threshold=float(args.outage_probability_threshold),
        qos_enforcement=args.qos_enforcement,
        bandwidth_mhz=PROTOCOL.bandwidth_mhz,
        data_rate_in_mb=True,
        protocol_mode="final",
        infeasible_penalty=float(args.infeasible_penalty),
        fading_seed=int(args.seed),
        allow_budget_override=False,
        acceptance_radius_override_m=float(args.acceptance_radius_m),
        arrival_mode=args.arrival_mode,
    )
    world.PROGRESS_WEIGHT = float(args.progress_weight)
    return world


def _fresh_evaluation_world(context):
    """Build the deterministic evaluation World without advancing global RNGs."""
    numpy_state = np.random.get_state()
    python_state = random.getstate()
    try:
        return _build_world(context)
    finally:
        np.random.set_state(numpy_state)
        random.setstate(python_state)


def create_agent(args, state_dim):
    bs_count = (
        int(args.g2a_bs_count)
        if bool(getattr(args, "g2a_bs_control", False))
        else 0
    )
    wrapper = CAPUDPPOAgent(
        state_dim=state_dim,
        action_dim=2,
        max_action=np.asarray(
            [PROTOCOL.speed_max_mps, np.pi], dtype=np.float32
        ),
        net_width=int(args.net_width),
        gamma=float(args.gamma),
        gae_lambda=float(args.gae_lambda),
        seed=int(args.seed),
        device=args.device,
        action_order="final",
        adaptation=capud_config_from_args(args),
        heading_representation=args.heading_representation,
        heading_residual_limit_rad=math.radians(
            args.heading_residual_limit_deg
        ),
        navigation_speed_floor_mps=float(args.navigation_speed_floor_mps),
        navigation_goal_radius_m=float(args.navigation_goal_radius_m),
        zero_heading_residual_init=not args.random_heading_residual_init,
        initial_log_std=(
            float(args.initial_log_std_speed),
            float(args.initial_log_std_heading),
        ),
        log_std_min=(
            float(args.log_std_min_speed),
            float(args.log_std_min_heading),
        ),
        bs_count=bs_count,
    )
    # CAPUDPPOAgent intentionally keeps its public wrapper small.  Replace the
    # wrapped PPO with the fully parameterized policy required by the formal CLI.
    wrapper.policy = PPOAgent(
        state_dim=state_dim,
        action_dim=2,
        max_action=np.asarray(
            [PROTOCOL.speed_max_mps, np.pi], dtype=np.float32
        ),
        net_width=int(args.net_width),
        actor_lr=float(args.learning_rate),
        critic_lr=float(args.critic_learning_rate),
        gamma=float(args.gamma),
        gae_lambda=float(args.gae_lambda),
        clip_ratio=float(args.clip_ratio),
        entropy_coef=float(args.entropy_coef),
        value_coef=float(args.value_coef),
        max_grad_norm=float(args.max_grad_norm),
        seed=int(args.seed),
        device=args.device,
        action_order="final",
        heading_representation=args.heading_representation,
        heading_residual_limit_rad=math.radians(
            args.heading_residual_limit_deg
        ),
        navigation_speed_floor_mps=float(args.navigation_speed_floor_mps),
        navigation_goal_radius_m=float(args.navigation_goal_radius_m),
        zero_heading_residual_init=not args.random_heading_residual_init,
        initial_log_std=(
            float(args.initial_log_std_speed),
            float(args.initial_log_std_heading),
        ),
        log_std_min=(
            float(args.log_std_min_speed),
            float(args.log_std_min_heading),
        ),
        sector_count=bs_count,
        physical_noise_policy=(
            args.capud_exploration_mode == "scheduled_physical"
        ),
    )
    return wrapper


def train_from_buffer(agent, transitions, args):
    values = np.asarray(
        [row["value"] for row in transitions], dtype=np.float32
    )
    next_values = np.asarray(
        [row["next_value"] for row in transitions], dtype=np.float32
    )
    rewards = np.asarray(
        [row["reward"] for row in transitions], dtype=np.float32
    )
    dones = np.asarray(
        [row["done"] for row in transitions], dtype=np.float32
    )
    returns, advantages = compute_gae(
        rewards,
        values,
        next_values,
        dones,
        gamma=float(args.gamma),
        gae_lambda=float(args.gae_lambda),
    )
    update_kwargs = {
        "states": np.asarray(
            [row["state"] for row in transitions]
        ),
        "actions": np.asarray(
            [row["latent_action"] for row in transitions]
        ),
        "old_log_probs": np.asarray(
            [row["log_prob"] for row in transitions]
        ),
        "policy_std_scales": np.asarray(
            [
                float(row.get("policy_std_scale", 1.0))
                for row in transitions
            ],
            dtype=np.float32,
        ),
        "returns": returns,
        "advantages": advantages,
        "epochs": int(args.update_epochs),
        "batch_size": int(args.batch_size),
        "demo": None,
        "bc_weight": 0.0,
        "demo_fraction": 0.0,
    }
    if bool(getattr(args, "g2a_bs_control", False)):
        update_kwargs["sector_actions"] = np.asarray(
            [int(row["bs_action"]) for row in transitions],
            dtype=np.int64,
        )
    if (
        getattr(args, "capud_exploration_mode", "legacy_post_sample")
        == "scheduled_physical"
    ):
        update_kwargs["physical_action_stds"] = np.asarray(
            [
                [
                    float(row["speed_std_mps"]),
                    float(row["heading_std_rad"]),
                ]
                for row in transitions
            ],
            dtype=np.float32,
        )
    return agent.update(
        **update_kwargs
    )


def collect_episode(
    agent,
    world,
    args,
    transitions,
    writer,
    global_step,
    *,
    episode=1,
    exploration_boost=1.0,
):
    """Run one guide-free episode and retain latent-action PPO transitions."""
    training_reward_config = reward_config_from_args(args)
    capud_config = capud_config_from_args(args)
    state, step = world.reset()
    episode_task_reward = 0.0
    episode_map_reward = 0.0
    episode_auxiliary_reward = 0.0
    episode_unvisited_penalty = 0.0
    episode_reward = 0.0
    zone_steps = {"poor": 0, "fair": 0, "good": 0}
    regime_steps = {
        "poor": 0,
        "fair": 0,
        "good": 0,
        "excellent": 0,
    }
    gate_applied_steps = 0
    episode_handovers = 0
    progress_suppressed_steps = 0
    episode_progress_suppressed = 0.0
    low_sinr_steps = 0
    selected_bs_counts = np.zeros(
        World.G2A_BS_STATE_DIM,
        dtype=int,
    )
    episode_length = 0
    done = False

    while not done:
        previous_state = np.asarray(state, dtype=np.float32).copy()
        previous_target = np.asarray(world.target_loc, dtype=float).copy()
        previous_distance = float(world.target_dis)
        action_std = None
        if capud_config.exploration_mode == "scheduled_physical":
            target_distance = float(
                math.hypot(
                    float(previous_state[2]),
                    float(previous_state[3]),
                )
                * float(PROTOCOL.world_length)
            )
            angle_noise, speed_noise_normalized = exploration_scales(
                int(episode),
                int(args.episodes),
                target_distance,
                angle_start=capud_config.exploration_angle_start_rad,
                angle_end=capud_config.exploration_angle_end_rad,
                distance_start=(
                    capud_config.exploration_speed_start_mps
                    / float(PROTOCOL.speed_max_mps)
                ),
                distance_end=(
                    capud_config.exploration_speed_end_mps
                    / float(PROTOCOL.speed_max_mps)
                ),
                decay_fraction=(
                    capud_config.exploration_decay_fraction
                ),
                boost=float(exploration_boost),
            )
            action_std = np.asarray(
                [
                    speed_noise_normalized
                    * float(PROTOCOL.speed_max_mps),
                    angle_noise,
                ],
                dtype=np.float32,
            )

        (
            latent_action,
            executed_action,
            log_prob,
            value,
            capud_metadata,
        ) = (
            agent.sample_action(
                state,
                sinr_db=float(world.current_g2a_sinr),
                action_std=action_std,
            )
            if action_std is not None
            else agent.sample_action(
                state,
                sinr_db=float(world.current_g2a_sinr),
            )
        )
        bs_action = None
        handover = False
        if bool(getattr(args, "g2a_bs_control", False)):
            if "bs_action" not in capud_metadata:
                raise ValueError(
                    "hybrid CAPUD agent must return a bs_action"
                )
            bs_action = int(capud_metadata["bs_action"])
            handover = bool(
                world.select_g2a_bs(bs_action)
            )
            episode_handovers += int(handover)
            selected_bs_counts[bs_action] += 1
        reward_totals_before = getattr(
            world,
            "reward_term_totals",
            {},
        )
        progress_before = float(
            reward_totals_before.get("progress", 0.0)
        )
        with contextlib.redirect_stdout(io.StringIO()):
            state, task_reward, done, step, _ = world.step_inside(
                executed_action,
                state,
                step,
            )
        map_reward = apply_training_reward_shaping(
            world,
            training_reward_config,
        )
        task_reward = float(task_reward) + map_reward
        progress_after = float(
            getattr(world, "reward_term_totals", {}).get(
                "progress",
                0.0,
            )
        )
        progress_delta = progress_after - progress_before

        same_target = np.allclose(
            np.asarray(world.target_loc, dtype=float),
            previous_target,
            rtol=0.0,
            atol=1e-12,
        )
        progress_m = (
            max(0.0, previous_distance - float(world.target_dis)) * 100.0
            if same_target
            else 0.0
        )
        auxiliary = communication_auxiliary_reward(
            sinr_db=float(world.current_g2a_sinr),
            progress_m=float(progress_m),
            max_speed_mps=PROTOCOL.speed_max_mps,
            delta_t_s=PROTOCOL.delta_t_s,
            outage_probability=float(
                world.current_g2a_outage_probability
            ),
            is_handover=handover,
            config=capud_config,
        )
        if capud_config.conditional_reward:
            if float(auxiliary.get("sinr_reward", 0.0)) != 0.0:
                world.add_reward_term(
                    "capud_sinr_quality",
                    float(auxiliary["sinr_reward"]),
                )
            if float(auxiliary.get("handover_penalty", 0.0)) != 0.0:
                world.add_reward_term(
                    "capud_handover_penalty",
                    float(auxiliary["handover_penalty"]),
                )
            if float(auxiliary.get("progress_gate_multiplier", 1.0)) == 0.0:
                task_reward -= progress_delta
                suppressed = -float(progress_delta)
                world.add_reward_term(
                    "capud_progress_suppressed",
                    suppressed,
                )
                episode_progress_suppressed += suppressed
                progress_suppressed_steps += 1
            if float(world.current_g2a_sinr) < float(
                capud_config.good_sinr_db
            ):
                low_sinr_steps += 1
        reward = float(task_reward) + float(auxiliary["total"])
        if done and not bool(getattr(world, "terminal", False)):
            traverse = list(getattr(world, "Traverse", []))
            traverse_order = int(
                getattr(world, "Traverse_order", len(traverse))
            )
            unvisited = max(0, len(traverse) - traverse_order)
            unvisited_penalty = (
                -float(
                    getattr(args, "unvisited_point_penalty", 0.0)
                )
                * unvisited
            )
            if unvisited_penalty:
                world.add_reward_term(
                    "capud_unvisited_point_penalty",
                    unvisited_penalty,
                )
                reward += unvisited_penalty
                episode_unvisited_penalty += unvisited_penalty

        global_step += 1
        episode_length += 1
        episode_task_reward += float(task_reward)
        episode_map_reward += map_reward
        episode_auxiliary_reward += float(auxiliary["total"])
        episode_reward += reward
        zone_steps[str(auxiliary["zone"])] += 1
        regime_steps[str(auxiliary["regime"])] += 1
        gate_applied_steps += int(bool(capud_metadata["applied"]))

        transitions.append(
            {
                "state": previous_state,
                "latent_action": np.asarray(
                    latent_action, dtype=np.float32
                ).copy(),
                "executed_action": np.asarray(
                    executed_action, dtype=np.float32
                ).copy(),
                "log_prob": float(log_prob),
                "value": float(value),
                "next_value": (
                    0.0 if done else float(agent.value_of(state))
                ),
                "reward": float(reward),
                "task_reward": float(task_reward),
                "auxiliary_reward": float(auxiliary["total"]),
                "policy_std_scale": float(
                    capud_metadata.get("policy_std_scale", 1.0)
                ),
                "bs_action": bs_action,
                "handover": bool(handover),
                "progress_delta": float(progress_delta),
                "progress_gate_multiplier": float(
                    auxiliary.get("progress_gate_multiplier", 1.0)
                ),
                "speed_std_mps": (
                    None
                    if action_std is None
                    else float(action_std[0])
                ),
                "heading_std_rad": (
                    None
                    if action_std is None
                    else float(action_std[1])
                ),
                "done": bool(done),
            }
        )
        writer.add_scalar(
            "rollout/latent_speed_mps",
            float(latent_action[0]),
            global_step,
        )
        writer.add_scalar(
            "rollout/executed_speed_mps",
            float(executed_action[0]),
            global_step,
        )
        writer.add_scalar(
            "rollout/capud_auxiliary_reward",
            float(auxiliary["total"]),
            global_step,
        )
        writer.add_scalar(
            "rollout/capud_handover",
            float(handover),
            global_step,
        )
        writer.add_scalar(
            "rollout/capud_progress_gate",
            float(auxiliary.get("progress_gate_multiplier", 1.0)),
            global_step,
        )
        if action_std is not None:
            writer.add_scalar(
                "rollout/capud_exploration_speed_std_mps",
                float(action_std[0]),
                global_step,
            )
            writer.add_scalar(
                "rollout/capud_exploration_heading_std_rad",
                float(action_std[1]),
                global_step,
            )

        if len(transitions) >= int(args.n_steps):
            metrics = train_from_buffer(agent, transitions, args)
            transitions.clear()
            writer.add_scalar(
                "train/policy_loss", metrics["policy_loss"], global_step
            )
            writer.add_scalar(
                "train/value_loss", metrics["value_loss"], global_step
            )
            writer.add_scalar(
                "train/entropy", metrics["entropy"], global_step
            )

    return {
        "episode_reward": float(episode_reward),
        "episode_task_reward": float(episode_task_reward),
        "episode_map_reward": float(episode_map_reward),
        "episode_auxiliary_reward": float(episode_auxiliary_reward),
        "episode_unvisited_penalty": float(
            episode_unvisited_penalty
        ),
        "episode_length": int(episode_length),
        "zone_poor_steps": int(zone_steps["poor"]),
        "zone_fair_steps": int(zone_steps["fair"]),
        "zone_good_steps": int(zone_steps["good"]),
        "regime_poor_steps": int(regime_steps["poor"]),
        "regime_fair_steps": int(regime_steps["fair"]),
        "regime_good_steps": int(regime_steps["good"]),
        "regime_excellent_steps": int(regime_steps["excellent"]),
        "gate_applied_steps": int(gate_applied_steps),
        "handover_count": int(episode_handovers),
        "progress_suppressed_steps": int(progress_suppressed_steps),
        "episode_progress_suppressed": float(
            episode_progress_suppressed
        ),
        "low_sinr_steps": int(low_sinr_steps),
        "selected_bs_counts": selected_bs_counts.tolist(),
        "global_step": int(global_step),
    }


def _public_best(eval_best):
    if eval_best is None:
        return None
    return {
        key: value
        for key, value in eval_best.items()
        if key not in ("visits", "reward_terms", "map_hashes")
    }


def _run_config(args, payloads, order, sequence_meta, state_dim, preflight):
    capud_config = capud_config_from_args(args)
    training_reward_config = reward_config_from_args(args)
    icc_positive_progress = (
        PROTOCOL.version
        == ICC_POSITIVE_PROGRESS_PROTOCOL_VERSION
    )
    paper_core = bool(
        capud_config.hybrid_association
        and (
            capud_config.conditional_reward
            or capud_config.exploration_mode == "scheduled_physical"
        )
    )
    if (
        not capud_config.hybrid_association
        and capud_config.exploration_mode == "scheduled_physical"
        and not capud_config.conditional_reward
    ):
        paper_core_version = (
            "capud-p3-continuous-shared-reward-td3-exploration-v6"
        )
    elif paper_core and capud_config.exploration_mode == "scheduled_physical":
        paper_core_version = (
            "capud-p3-hybrid-bs-calibrated-map-td3-exploration-v4"
            if capud_config.conditional_reward
            else "capud-p3-hybrid-bs-td3-exploration-shared-reward-v5"
        )
    elif paper_core:
        paper_core_version = (
            "capud-p3-hybrid-bs-calibrated-map-v3"
        )
    else:
        paper_core_version = None
    capud_specific_reward_disabled = bool(
        not capud_config.conditional_reward
        and max(
            abs(value)
            for value in capud_config.zone_rewards
        )
        == 0.0
        and capud_config.progress_reward_weight == 0.0
        and capud_config.outage_penalty_weight == 0.0
    )
    sinr_calibration = (
        {
            "source": (
                "RadioMap_G2A.npz best-sector "
                "sector_sinr_lower_bound_linear"
            ),
            "rule": (
                "poor=protocol outage SINR threshold; "
                "good=rounded map median (p50); "
                "excellent=rounded map p90"
            ),
            "thresholds_db": {
                "poor": float(capud_config.poor_sinr_db),
                "good": float(capud_config.good_sinr_db),
                "excellent": float(
                    capud_config.excellent_sinr_db
                ),
            },
            "map_quantiles": _g2a_best_sector_sinr_quantiles(),
        }
        if capud_config.conditional_reward
        else None
    )
    return {
        **vars(args),
        "heading_residual_limit_deg": (
            float(args.heading_residual_limit_deg)
            if args.heading_representation == "target_bearing_residual"
            else None
        ),
        "algorithm": "ppo",
        "base_agent": "ppo",
        "method": METHOD,
        "method_display_name": (
            "CAPUD hybrid BS PPO (P3 adapted)"
            if capud_specific_reward_disabled
            and capud_config.hybrid_association
            else "CAPUD paper-core hybrid PPO (P3 adapted)"
            if paper_core
            else METHOD_DISPLAY_NAME
        ),
        "capud_inspired": True,
        "capud_paper_core": paper_core,
        "capud_paper_core_version": paper_core_version,
        "capud_specific_reward_disabled": (
            capud_specific_reward_disabled
        ),
        "capud_sinr_calibration": sinr_calibration,
        "capud_adaptation": {
            **CAPUDPPOAgent.adaptation_metadata(capud_config),
            "config": asdict(capud_config),
        },
        "teacher": "none",
        "guide_prob": 0.0,
        "guide_min_prob": 0.0,
        "guided_warmup_episodes": 0,
        "bc_weight": 0.0,
        "bc_min_weight": 0.0,
        "demo_fraction": 0.0,
        "a2g_blind": True,
        "navigation_speed_floor_mps": float(args.navigation_speed_floor_mps),
        "navigation_goal_radius_m": float(args.navigation_goal_radius_m),
        "state_dim": int(state_dim),
        "state_schema": (
            CAPUD_HYBRID_BS_A2G_BLIND_STATE_SCHEMA
            if capud_config.hybrid_association
            else A2G_BLIND_STATE_SCHEMA
        ),
        "variant": "baseline",
        "qos_constraint": "max_contiguous_outage",
        "objective_w1": 0.5,
        "objective_w2": 0.5,
        "order": [int(node) for node in order],
        "payloads_mb": payloads.tolist(),
        "sequence_method": sequence_meta["method"],
        "sequence_meta": sequence_meta,
        "map_hashes": _final_map_hashes(),
        "preflight_success": bool(preflight["success"]),
        "preflight_allowed_failure": bool(
            args.allow_preflight_failure and not preflight["success"]
        ),
        "allow_preflight_failure": bool(args.allow_preflight_failure),
        "model_selection": (
            "eval_best: feasible first, then minimum weighted T + tau"
        ),
        "evaluation_control": (
            "deterministic policy mean and argmax G2A base station "
            "(no sampling, no guidance)"
        ),
        "training_objective": (
            "clipped PPO surrogate with GAE; PPO ratios use latent "
            "[speed, heading] continuous actions"
            + (
                " and joint categorical G2A base-station actions; the "
                "serving sector follows fixed boresight geometry"
                if capud_config.hybrid_association
                else ""
            )
        ),
        "execution_transformation": (
            "physical-action Gaussian PPO with TD3-matched scheduled "
            "heading/speed exploration"
            if capud_config.exploration_mode == "scheduled_physical"
            else "CAPUD adaptive Gaussian standard deviation inside PPO policy"
            if capud_config.exploration_mode == "policy_std"
            else "legacy CAPUD communication-aware post-sample perturbation"
        ),
        "reward_schema": (
            (
                "G2A-only original v15 rewards with ICC positive net progress "
                "max(0, progress_m); CAPUD-specific rewards disabled; x0.01"
            )
            if icc_positive_progress and capud_specific_reward_disabled
            else
            (
                "G2A-only World task reward plus dense G2A outage-risk/"
                "upload-waiting shaping, with CAPUD's excellent/good/"
                "low-SINR reward branches, low-SINR progress suppression, "
                "and handover penalty; no A2G map"
            )
            if capud_config.conditional_reward
            else (
                "G2A-only shared World task reward plus the exact same dense "
                "G2A outage-risk/upload-waiting shaping used by EEGA-TD3 and "
                "SA-D3QN; all CAPUD-specific auxiliary reward terms are "
                "disabled; no A2G map"
            )
            if capud_specific_reward_disabled
            else (
                "G2A-only World task reward plus dense G2A outage-risk/upload "
                "waiting shaping, conditional feasible-completion outcome "
                "reward, and CAPUD G2A SINR-zone auxiliary terms; no A2G map"
            )
        ),
        "progress_schema": (
            World.ICC_PROGRESS_SCHEMA
            if icc_positive_progress
            else World.PROGRESS_SCHEMA
        ),
        "reward_parameters": {
            "progress_weight": float(training_reward_config.progress_weight),
            "outage_risk_weight": float(
                training_reward_config.outage_risk_weight
            ),
            "contiguous_outage_weight": float(
                training_reward_config.contiguous_outage_weight
            ),
            "contiguous_outage_penalty_cap": (
                None
                if training_reward_config.contiguous_outage_penalty_cap
                is None
                else float(
                    training_reward_config.contiguous_outage_penalty_cap
                )
            ),
            "infeasible_penalty": float(args.infeasible_penalty),
            "unvisited_point_penalty": float(
                args.unvisited_point_penalty
            ),
            "a2g_potential_weight": 0.0,
            "a2g_upload_margin_weight": 0.0,
            "a2g_upload_safety_margin_s": float(
                training_reward_config.a2g_upload_safety_margin_s
            ),
            "upload_delay_weight": float(
                training_reward_config.upload_delay_weight
            ),
            "upload_rate_weight": 0.0,
            "upload_rate_reference_mb_s": float(
                training_reward_config.upload_rate_reference_mb_s
            ),
            "boundary_event_penalty_s": float(
                World.BOUNDARY_EVENT_PENALTY_S
            ),
            "boundary_soft_margin_m": float(World.BOUNDARY_SOFT_MARGIN_M),
            "boundary_soft_penalty_s": float(World.BOUNDARY_SOFT_PENALTY_S),
            "feasible_completion_reward": float(
                World.FEASIBLE_COMPLETION_REWARD
            ),
            "infeasible_completion_penalty": float(
                World.INFEASIBLE_COMPLETION_PENALTY
            ),
            "capud_auxiliary_reward_scale": float(
                capud_config.reward_scale
            ),
            "capud_effective_zone_rewards": [
                float(value * capud_config.reward_scale)
                for value in capud_config.zone_rewards
            ],
            "capud_effective_progress_reward_weight": float(
                capud_config.progress_reward_weight
                * capud_config.reward_scale
            ),
            "capud_effective_outage_penalty_weight": float(
                capud_config.outage_penalty_weight
                * capud_config.reward_scale
            ),
            "capud_conditional_reward": bool(
                capud_config.conditional_reward
            ),
            "capud_specific_reward_disabled": bool(
                capud_specific_reward_disabled
            ),
            "capud_paper_exploration_gate": bool(
                capud_config.paper_exploration_gate
            ),
            "capud_poor_sinr_db": float(
                capud_config.poor_sinr_db
            ),
            "capud_excellent_sinr_db": float(
                capud_config.excellent_sinr_db
            ),
            "capud_good_sinr_db": float(
                capud_config.good_sinr_db
            ),
            "capud_mu_progress": float(capud_config.mu_progress),
            "capud_progress_reward_source": (
                "shared World ICC positive net progress; CAPUD auxiliary "
                "progress branch disabled"
                if icc_positive_progress
                else "shared World normalized progress, retained in Good/"
                "Excellent and suppressed below the calibrated Good "
                "threshold; mu_progress is the source-paper nominal weight"
            ),
            "capud_mu_handover": float(capud_config.mu_handover),
            "capud_mu_good_sinr": float(capud_config.mu_good_sinr),
            "capud_mu_low_sinr": float(capud_config.mu_low_sinr),
            "capud_effective_mu_handover": float(
                capud_config.mu_handover
                * capud_config.reward_scale
            ),
            "capud_effective_mu_good_sinr": float(
                capud_config.mu_good_sinr
                * capud_config.reward_scale
            ),
            "capud_effective_mu_low_sinr": float(
                capud_config.mu_low_sinr
                * capud_config.reward_scale
            ),
            "capud_hybrid_association": bool(
                capud_config.hybrid_association
            ),
            "capud_exploration_mode": (
                capud_config.exploration_mode
            ),
            "capud_exploration_angle_start_rad": float(
                capud_config.exploration_angle_start_rad
            ),
            "capud_exploration_angle_end_rad": float(
                capud_config.exploration_angle_end_rad
            ),
            "capud_exploration_speed_start_mps": float(
                capud_config.exploration_speed_start_mps
            ),
            "capud_exploration_speed_end_mps": float(
                capud_config.exploration_speed_end_mps
            ),
            "capud_exploration_decay_fraction": float(
                capud_config.exploration_decay_fraction
            ),
            "capud_exploration_stagnation_window": int(
                capud_config.exploration_stagnation_window
            ),
            "capud_exploration_stagnation_patience": int(
                capud_config.exploration_stagnation_patience
            ),
            "capud_exploration_stagnation_boost": float(
                capud_config.exploration_stagnation_boost
            ),
            "capud_exploration_stagnation_max_boost": float(
                capud_config.exploration_stagnation_max_boost
            ),
            "g2a_bs_count": int(capud_config.bs_count),
            "g2a_bs_control": bool(
                capud_config.hybrid_association
            ),
        },
        "demonstration": "none",
        "guide_schedule": "none",
        "bc_schedule": "none",
        "demo_sampling_fraction": 0.0,
        "protocol_mode": "final",
        "protocol_version": PROTOCOL.version,
        "protocol": PROTOCOL.as_dict(),
        "delta_t_s": PROTOCOL.delta_t_s,
        "dist_max": PROTOCOL.world_speed_max,
        "bandwidth_mhz": PROTOCOL.bandwidth_mhz,
        "training_episodes": int(args.episodes),
    }


@dataclass(frozen=True)
class RunnerDependencies:
    world_factory: Callable = make_world
    preflight_runner: Callable = run_preflight
    eval_context_loader: Callable = load_run_context
    eval_world_factory: Callable = _fresh_evaluation_world
    rollout_fn: Callable = rollout
    agent_factory: Callable = create_agent
    writer_factory: Callable = SummaryWriter
    selection_fn: Callable = selection_key


def run_training(args, dependencies: RunnerDependencies | None = None) -> Path:
    dependencies = RunnerDependencies() if dependencies is None else dependencies
    _validate_required_cli(args)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
    if hasattr(torch, "mps") and torch.mps.is_available():
        torch.mps.manual_seed(args.seed)

    payloads = PROTOCOL.payloads(args.data_level)
    order, sequence_meta = build_order(args)
    output_paths = build_output_paths(
        args.output_root,
        args.data_level,
        "ppo",
        variant="baseline",
    )
    run_dir = Path(output_paths["root"])
    model_dir = run_dir / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    preflight_dir = run_dir / "preflight"
    preflight_dir.mkdir(parents=True, exist_ok=True)

    world = dependencies.world_factory(args, order, payloads)
    preflight = dependencies.preflight_runner(
        args.data_level,
        preflight_dir,
        order=order,
        outage_max_s=args.outage_max_s,
        total_steps=args.total_steps,
        a2g_blind=True,
        outage_probability_threshold=args.outage_probability_threshold,
        qos_enforcement=args.qos_enforcement,
        delta_t=PROTOCOL.delta_t_s,
        bandwidth_mhz=PROTOCOL.bandwidth_mhz,
        protocol_mode="final",
        allow_budget_override=False,
        acceptance_radius_override_m=float(args.acceptance_radius_m),
        arrival_mode=args.arrival_mode,
    )
    if preflight.get("map_hashes") != _final_map_hashes():
        raise ValueError("preflight radio-map hashes differ from the frozen maps")

    config = _run_config(
        args,
        payloads,
        order,
        sequence_meta,
        int(world.state_dim),
        preflight,
    )
    (run_dir / "run_config.json").write_text(
        json.dumps(config, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    if not preflight["success"] and not args.allow_preflight_failure:
        raise RuntimeError(
            "Full-mission preflight failed; CAPUD training was not started"
        )
    if args.preflight_only:
        return run_dir

    writer = dependencies.writer_factory(output_paths["logs"])
    try:
        eval_context = dependencies.eval_context_loader(run_dir)
        agent = dependencies.agent_factory(args, int(world.state_dim))
        navigation_pretrain = None
        if int(args.target_bearing_pretrain_updates) > 0:
            target_states, target_actions = make_target_bearing_dataset(
                world,
                samples=int(args.target_bearing_pretrain_samples),
                seed=int(args.seed),
            )
            target_loss = agent.pretrain_actor(
                target_states,
                target_actions,
                updates=int(args.target_bearing_pretrain_updates),
                batch_size=int(args.batch_size),
            )
            agent.set_navigation_anchor(
                target_states,
                target_actions,
                float(args.target_bearing_anchor_weight),
            )
            agent.save_actor(
                model_dir / "ppo_ppo_actorpretrained_navigation.pth"
            )
            navigation_pretrain = {
                "samples": int(len(target_states)),
                "updates": int(args.target_bearing_pretrain_updates),
                "loss": float(target_loss),
                "anchor_weight": float(args.target_bearing_anchor_weight),
            }
            config["navigation_pretraining"] = navigation_pretrain
            (run_dir / "run_config.json").write_text(
                json.dumps(config, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            (run_dir / "navigation_pretraining.json").write_text(
                json.dumps(navigation_pretrain, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
        eval_history = []
        eval_best = None
        transitions = []
        rewards = []
        task_rewards = []
        map_rewards = []
        auxiliary_rewards = []
        unvisited_penalties = []
        lengths = []
        guided = []
        global_steps = []
        zone_poor_steps = []
        zone_fair_steps = []
        zone_good_steps = []
        regime_poor_steps = []
        regime_fair_steps = []
        regime_good_steps = []
        regime_excellent_steps = []
        gate_applied_steps = []
        handover_counts = []
        progress_suppressed_steps = []
        progress_suppressed_rewards = []
        low_sinr_steps = []
        selected_bs_counts = []
        global_step = 0
        capud_config = capud_config_from_args(args)
        stagnation_boost = (
            StagnationBoost(
                window=capud_config.exploration_stagnation_window,
                patience=capud_config.exploration_stagnation_patience,
                boost_factor=capud_config.exploration_stagnation_boost,
                max_boost=capud_config.exploration_stagnation_max_boost,
            )
            if capud_config.exploration_mode == "scheduled_physical"
            else None
        )

        def save_actor(label):
            agent.save_actor(
                model_dir / f"ppo_ppo_actor{label}.pth"
            )

        def evaluate(episode, *, select_best=True):
            nonlocal eval_best
            eval_world = dependencies.eval_world_factory(eval_context)
            report, trace = dependencies.rollout_fn(
                eval_context,
                eval_world,
                agent.deterministic_action,
            )
            item = {"episode": int(episode), **report}
            eval_history.append(item)
            if select_best and (
                eval_best is None
                or dependencies.selection_fn(
                    report,
                    args.objective_w1,
                    args.objective_w2,
                ) < dependencies.selection_fn(
                    eval_best,
                    args.objective_w1,
                    args.objective_w2,
                )
            ):
                eval_best = item
                save_actor("eval_best")
                best_dir = run_dir / "eval" / "eval_best"
                best_dir.mkdir(parents=True, exist_ok=True)
                (best_dir / "metrics.json").write_text(
                    json.dumps(report, indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )
                if trace is not None:
                    np.savez(best_dir / "trajectory.npz", **trace)
            (run_dir / "eval_history.json").write_text(
                json.dumps(
                    {
                        "eval_best": _public_best(eval_best),
                        "history": eval_history,
                    },
                    indent=2,
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )
            writer.add_scalar(
                "eval/success", float(report["success"]), episode
            )
            writer.add_scalar(
                "eval/objective_s",
                float(report["task_time_s"])
                + float(report["transmission_delay_s"]),
                episode,
            )
            writer.add_scalar(
                "eval/max_contiguous_outage_s",
                float(report["outage_time_s"]),
                episode,
            )
            return item

        if navigation_pretrain is not None:
            initial = evaluate(0, select_best=False)
            (run_dir / "pretrained_navigation_eval.json").write_text(
                json.dumps(
                    {
                        "navigation_pretraining": navigation_pretrain,
                        "evaluation": _public_best(initial),
                    },
                    indent=2,
                    ensure_ascii=False,
                ),
                encoding="utf-8",
            )

        for episode in range(1, int(args.episodes) + 1):
            stats = collect_episode(
                agent,
                world,
                args,
                transitions,
                writer,
                global_step,
                episode=episode,
                exploration_boost=(
                    1.0
                    if stagnation_boost is None
                    else float(stagnation_boost.multiplier)
                ),
            )
            global_step = int(stats["global_step"])
            rewards.append(stats["episode_reward"])
            task_rewards.append(stats["episode_task_reward"])
            map_rewards.append(stats["episode_map_reward"])
            auxiliary_rewards.append(stats["episode_auxiliary_reward"])
            unvisited_penalties.append(
                stats["episode_unvisited_penalty"]
            )
            lengths.append(stats["episode_length"])
            guided.append(False)
            global_steps.append(global_step)
            zone_poor_steps.append(stats["zone_poor_steps"])
            zone_fair_steps.append(stats["zone_fair_steps"])
            zone_good_steps.append(stats["zone_good_steps"])
            regime_poor_steps.append(stats["regime_poor_steps"])
            regime_fair_steps.append(stats["regime_fair_steps"])
            regime_good_steps.append(stats["regime_good_steps"])
            regime_excellent_steps.append(
                stats["regime_excellent_steps"]
            )
            gate_applied_steps.append(stats["gate_applied_steps"])
            handover_counts.append(stats["handover_count"])
            progress_suppressed_steps.append(
                stats["progress_suppressed_steps"]
            )
            progress_suppressed_rewards.append(
                stats["episode_progress_suppressed"]
            )
            low_sinr_steps.append(stats["low_sinr_steps"])
            selected_bs_counts.append(
                stats["selected_bs_counts"]
            )

            writer.add_scalar(
                "episode/reward", stats["episode_reward"], episode
            )
            writer.add_scalar(
                "episode/task_reward", stats["episode_task_reward"], episode
            )
            writer.add_scalar(
                "episode/auxiliary_reward",
                stats["episode_auxiliary_reward"],
                episode,
            )
            writer.add_scalar(
                "episode/unvisited_point_penalty",
                stats["episode_unvisited_penalty"],
                episode,
            )
            writer.add_scalar(
                "episode/steps", stats["episode_length"], episode
            )
            writer.add_scalar(
                "episode/capud_handovers",
                stats["handover_count"],
                episode,
            )
            writer.add_scalar(
                "episode/capud_progress_suppressed_steps",
                stats["progress_suppressed_steps"],
                episode,
            )
            if stagnation_boost is not None:
                stagnation_boost.update(stats["episode_reward"])
                writer.add_scalar(
                    "episode/capud_exploration_boost",
                    float(stagnation_boost.multiplier),
                    episode,
                )

            if episode % int(args.checkpoint_interval) == 0:
                save_actor(episode)
            if episode % int(args.eval_interval) == 0 or episode == args.episodes:
                evaluate(episode)

        if len(transitions) >= 2:
            train_from_buffer(agent, transitions, args)
        save_actor(args.episodes)
        history = {
            "episode_rewards": np.asarray(rewards, dtype=float),
            "episode_task_rewards": np.asarray(task_rewards, dtype=float),
            "episode_map_rewards": np.asarray(map_rewards, dtype=float),
            "episode_auxiliary_rewards": np.asarray(
                auxiliary_rewards, dtype=float
            ),
            "episode_unvisited_point_penalties": np.asarray(
                unvisited_penalties, dtype=float
            ),
            "episode_lengths": np.asarray(lengths, dtype=int),
            "episode_guided": np.asarray(guided, dtype=bool),
            "global_steps": np.asarray(global_steps, dtype=int),
            "capud_zone_poor_steps": np.asarray(
                zone_poor_steps, dtype=int
            ),
            "capud_zone_fair_steps": np.asarray(
                zone_fair_steps, dtype=int
            ),
            "capud_zone_good_steps": np.asarray(
                zone_good_steps, dtype=int
            ),
            "capud_regime_poor_steps": np.asarray(
                regime_poor_steps, dtype=int
            ),
            "capud_regime_fair_steps": np.asarray(
                regime_fair_steps, dtype=int
            ),
            "capud_regime_good_steps": np.asarray(
                regime_good_steps, dtype=int
            ),
            "capud_regime_excellent_steps": np.asarray(
                regime_excellent_steps, dtype=int
            ),
            "capud_gate_applied_steps": np.asarray(
                gate_applied_steps, dtype=int
            ),
            "capud_handover_counts": np.asarray(
                handover_counts, dtype=int
            ),
            "capud_progress_suppressed_steps": np.asarray(
                progress_suppressed_steps, dtype=int
            ),
            "capud_progress_suppressed_rewards": np.asarray(
                progress_suppressed_rewards, dtype=float
            ),
            "capud_low_sinr_steps": np.asarray(
                low_sinr_steps, dtype=int
            ),
            "capud_selected_bs_counts": np.asarray(
                selected_bs_counts, dtype=int
            ),
        }
        np.savez(run_dir / "training_history.npz", **history)
        np.savez(
            run_dir / "UAV_TD3_improved.npz",
            ep_rewards=history["episode_rewards"],
            ep_guided=history["episode_guided"],
            episode_lengths=history["episode_lengths"],
            global_steps=history["global_steps"],
        )
        return run_dir
    finally:
        writer.close()


def main() -> None:
    args = create_parser().parse_args()
    run_dir = run_training(args)
    print(run_dir)


if __name__ == "__main__":
    main()
