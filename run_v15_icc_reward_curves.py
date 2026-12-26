#!/usr/bin/env python3
"""Run isolated V15 algorithms with ICC kinematics and progress reward."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
ALGORITHMS = ("drm_ho", "eega_td3", "sa_d3qn", "capud_ppo")
BASELINES = ("eega_td3", "sa_d3qn", "capud_ppo")
STABILIZED_BASELINES = ("eega_td3", "sa_d3qn")
DRM_LOOKAHEAD_ON = "drm_ho_lookahead_on"
SELECTABLE_ALGORITHMS = (*ALGORITHMS, DRM_LOOKAHEAD_ON)


def build_commands(args, output_root: Path) -> dict[str, list[str]]:
    common = [
        "--data_level",
        args.level,
        "--episodes",
        str(args.episodes),
        "--seed",
        str(args.seed),
        "--total_steps",
        "2000",
        "--outage_max_s",
        "5",
        "--acceptance_radius_m",
        "20",
        "--arrival_mode",
        "segment",
    ]
    preflight = ["--preflight_only"] if args.preflight_only else []
    failure = ["--allow_preflight_failure"] if args.allow_preflight_failure else []

    sinr_common = [
        "--protocol_mode",
        "final",
        "--qos_enforcement",
        "continue",
        "--gamma",
        "0.999",
        "--teacher",
        "none",
        "--guide_prob",
        "0",
        "--guide_min_prob",
        "0",
        "--bc_weight",
        "0",
        "--bc_min_weight",
        "0",
        "--demo_fraction",
        "0",
        "--exploration_strategy",
        "icc_adaptive",
        "--max_exploration",
        "0.7",
        "--min_exploration",
        "0.2",
        "--progress_weight",
        "4",
        "--outage_risk_weight",
        "40",
        "--contiguous_outage_weight",
        "200",
        "--upload_delay_weight",
        "10",
        "--feasible_completion_reward",
        "2000",
        "--infeasible_completion_penalty",
        "2000",
        "--actor_learning_rate",
        "1e-4",
        "--critic_learning_rate",
        "1e-3",
        "--actor_update_frequency",
        "1",
        "--train_memory_size",
        "2000",
        "--eval_interval",
        str(args.eval_interval),
    ]
    drm = [
        sys.executable,
        "Train_SINR.py",
        "--algorithm",
        "td3_bc",
        "--device",
        args.device,
        "--output_root",
        str(output_root / "drm_ho"),
        "--variant",
        "paper_lookahead",
        "--disable_lookahead",
        "--map_neighborhood_steps",
        "5",
        "--heading_representation",
        "target_bearing_residual",
        "--heading_residual_limit_deg",
        "30",
        "--navigation_speed_floor_mps",
        "10",
        "--navigation_goal_radius_m",
        "10",
        "--a2g_potential_weight",
        "0",
        "--a2g_upload_margin_weight",
        "0",
        "--a2g_upload_safety_margin_s",
        "2",
        "--upload_rate_weight",
        "0",
        "--upload_rate_reference_mb_s",
        "10",
        "--order",
        "1,8,6,5,4,7,2,3",
        *common,
        *sinr_common,
        *preflight,
        *failure,
    ]
    drm_lookahead_on = list(drm)
    output_index = drm_lookahead_on.index("--output_root") + 1
    drm_lookahead_on[output_index] = str(
        output_root / "drm_ho_lookahead_on"
    )
    lookahead_index = drm_lookahead_on.index("--disable_lookahead")
    drm_lookahead_on[lookahead_index] = "--lookahead_enabled"
    eega = [
        sys.executable,
        "Train_SINR.py",
        "--algorithm",
        "td3",
        "--device",
        args.device,
        "--output_root",
        str(output_root / "eega_td3"),
        "--variant",
        "baseline",
        "--a2g_blind",
        "--heading_representation",
        "target_bearing_residual",
        "--heading_residual_limit_deg",
        "30",
        "--navigation_speed_floor_mps",
        "5",
        "--navigation_goal_radius_m",
        "10",
        "--a2g_potential_weight",
        "0",
        "--a2g_upload_margin_weight",
        "0",
        "--upload_rate_weight",
        "0",
        "--reward_profile",
        "icc_stabilized",
        "--order",
        "4,3,7,2,5,1,6,8",
        *common,
        *sinr_common,
        *preflight,
        *failure,
    ]
    d3qn = [
        sys.executable,
        "Train_D3QN.py",
        "--protocol_mode",
        "final",
        "--device",
        args.device,
        "--output_root",
        str(output_root / "sa_d3qn"),
        "--qos_enforcement",
        "continue",
        "--gamma",
        "0.999",
        "--progress_weight",
        "4",
        "--outage_risk_weight",
        "40",
        "--contiguous_outage_weight",
        "200",
        "--upload_delay_weight",
        "10",
        "--a2g_potential_weight",
        "0",
        "--a2g_upload_margin_weight",
        "0",
        "--upload_rate_weight",
        "0",
        "--reward_profile",
        "icc_stabilized",
        "--teacher",
        "none",
        "--guide_prob",
        "0",
        "--guide_min_prob",
        "0",
        "--bc_weight",
        "0",
        "--bc_min_weight",
        "0",
        "--demo_fraction",
        "0",
        "--pretrain_demo_episodes",
        "0",
        "--pretrain_updates",
        "0",
        "--target_bearing_pretrain_updates",
        "0",
        "--mapguide_navigation_pretrain_trajectories",
        "0",
        "--mapguide_navigation_pretrain_updates",
        "0",
        "--a2g_blind",
        "--order",
        "1,8,6,5,2,7,3,4",
        "--epsilon_schedule",
        "episode",
        "--epsilon_decay_fraction",
        "0.65",
        "--epsilon_start",
        "1.0",
        "--epsilon_end",
        "0.15",
        "--train_start",
        "2000",
        "--train_frequency",
        "2",
        "--n_step",
        "10",
        "--target_update_interval",
        "1000",
        "--navigation_heading_limit_deg",
        "30",
        "--batch_size",
        "256",
        "--net_width",
        "256",
        "--learning_rate",
        "1e-4",
        "--eval_interval",
        str(args.eval_interval),
        *common,
        *preflight,
        *failure,
    ]
    capud = [
        sys.executable,
        "Train_CAPUD.py",
        "--device",
        args.device,
        "--output_root",
        str(output_root / "capud_ppo"),
        "--qos_enforcement",
        "continue",
        "--teacher",
        "none",
        "--variant",
        "baseline",
        "--order",
        "1,2,7,3,4,5,6,8",
        "--progress_weight",
        "4",
        "--outage_risk_weight",
        "40",
        "--contiguous_outage_weight",
        "200",
        "--upload_delay_weight",
        "10",
        "--a2g_potential_weight",
        "0",
        "--a2g_upload_margin_weight",
        "0",
        "--upload_rate_weight",
        "0",
        "--infeasible_penalty",
        "1000",
        "--unvisited_point_penalty",
        "0",
        "--heading_representation",
        "target_bearing_residual",
        "--heading_residual_limit_deg",
        "30",
        "--navigation_speed_floor_mps",
        "5",
        "--navigation_goal_radius_m",
        "10",
        "--capud_exploration_mode",
        "policy_std",
        "--exploration_strategy",
        "scheduled_adaptive",
        "--initial_log_std_speed",
        "-1.2",
        "--initial_log_std_heading",
        "0.15",
        "--log_std_min_speed",
        "-1.5",
        "--log_std_min_heading",
        "-0.4",
        "--entropy_coef",
        "0.005",
        "--n_steps",
        "1024",
        "--batch_size",
        "256",
        "--update_epochs",
        "10",
        "--learning_rate",
        "3e-4",
        "--critic_learning_rate",
        "1e-3",
        "--capud_auxiliary_reward_scale",
        "0.01",
        "--capud_zone_reward_magnitude",
        "0",
        "--capud_progress_reward_weight",
        "0",
        "--capud_outage_penalty_weight",
        "0",
        "--eval_interval",
        str(args.eval_interval),
        *common,
        *preflight,
        *failure,
    ]
    return {
        "drm_ho": drm,
        DRM_LOOKAHEAD_ON: drm_lookahead_on,
        "eega_td3": eega,
        "sa_d3qn": d3qn,
        "capud_ppo": capud,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--algorithm",
        choices=(
            *SELECTABLE_ALGORITHMS,
            "baselines",
            "stabilized_baselines",
            "all",
        ),
        default="all",
    )
    parser.add_argument("--level", choices=("low", "medium", "high"), default="medium")
    parser.add_argument("--episodes", type=int, default=30)
    parser.add_argument("--eval_interval", type=int, default=25)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    parser.add_argument(
        "--output_root",
        type=Path,
        default=ROOT
        / "journal_results"
        / "v15-icc-progress-short30-unified-reward-v2",
    )
    parser.add_argument("--preflight_only", action="store_true")
    parser.add_argument("--allow_preflight_failure", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    output_root = args.output_root.resolve()
    log_root = output_root / "logs"
    log_root.mkdir(parents=True, exist_ok=True)
    commands = build_commands(args, output_root)
    if args.algorithm == "all":
        selected = list(ALGORITHMS)
    elif args.algorithm == "baselines":
        selected = list(BASELINES)
    elif args.algorithm == "stabilized_baselines":
        selected = list(STABILIZED_BASELINES)
    else:
        selected = [args.algorithm]
    env = os.environ.copy()
    env.update(
        {
            "SIMULATION_PROTOCOL_VERSION": "v16",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
        }
    )
    processes = {}
    log_handles = {}
    for name in selected:
        log_name = f"{name}_{args.level}.log"
        handle = (log_root / log_name).open("w", encoding="utf-8")
        log_handles[name] = handle
        processes[name] = subprocess.Popen(
            commands[name],
            cwd=ROOT,
            env=env,
            stdout=handle,
            stderr=subprocess.STDOUT,
        )
    failures = {}
    for name, process in processes.items():
        code = process.wait()
        if code:
            failures[name] = code
        log_handles[name].close()
    if failures:
        raise SystemExit(f"failed algorithms: {failures}")


if __name__ == "__main__":
    main()
