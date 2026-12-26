#!/usr/bin/env python3
"""Re-evaluate half-step J/L actors with the original V15 formal protocol.

Training actors come from the 0.5 s / 2000-step V17 protocol.  Candidate
selection is reconstructed offline with the original V15 0.1 s / 10000-step
deterministic evaluation protocol.  Training updates do not depend on this
evaluation, so no policy retraining is required for the re-ranking itself.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import shutil
import tempfile
from pathlib import Path

os.environ["SIMULATION_PROTOCOL_VERSION"] = "v15"

import numpy as np

from evaluate_policy import (
    evaluate_checkpoint,
    load_run_context,
    selection_key,
)
from jl_lookahead_scan_profiles import training_profiles_for_level
from simulation_protocol import PROTOCOL


ROOT = Path(__file__).resolve().parent
DEFAULT_RUN_ROOT = (
    ROOT
    / "journal_results"
    / "jl-lookahead-scan-v15-high-halfstep-formal-eval-100ep-v1"
)
LEVEL = "high"
EVAL_INTERVAL = 25
EPISODES = 100


def formal_eval_config(training_config: dict) -> dict:
    """Return a V15-formal config compatible with the trained actor."""
    config = copy.deepcopy(training_config)
    config["protocol"] = PROTOCOL.as_dict()
    config["protocol_version"] = PROTOCOL.version
    config["total_steps"] = PROTOCOL.horizon_steps
    config["delta_t_s"] = PROTOCOL.delta_t_s
    config["dist_max"] = PROTOCOL.world_speed_max
    return config


def _candidate_episodes() -> tuple[int, ...]:
    return tuple(range(EVAL_INTERVAL, EPISODES + 1, EVAL_INTERVAL))


def _actor_path(run_dir: Path, episode: int) -> Path:
    return run_dir / "models" / f"td3_bc_td3_actor{episode}.pth"


def _public_report(report: dict, episode: int) -> dict:
    return {
        "episode": episode,
        **{
            key: report[key]
            for key in (
                "success",
                "mission_complete",
                "qos_feasible",
                "constraint_satisfied",
                "outage_budget_exceeded",
                "termination_reason",
                "visited_inspection_points",
                "expected_inspection_points",
                "uploaded_mb",
                "expected_upload_mb",
                "task_time_s",
                "transmission_delay_s",
                "outage_time_s",
                "max_contiguous_outage_s",
                "outage_limit_s",
                "total_outage_time_s",
                "total_return",
                "trajectory_steps",
                "evaluation_delta_t_s",
                "policy_interval_s",
                "mean_upload_rate_mb_s",
                "mean_uplink_rate_all_samples_mb_s",
                "boundary_violations",
                "stall_steps",
                "max_stall_run",
                "checkpoint",
            )
            if key in report
        },
    }


def evaluate_profile(run_root: Path, profile, episodes: tuple[int, ...]) -> dict:
    run_dir = (
        run_root
        / profile.profile_id
        / "paper_lookahead"
        / LEVEL
        / "td3_bc"
    )
    training_config_path = run_dir / "run_config.json"
    if not training_config_path.is_file():
        raise FileNotFoundError(training_config_path)
    training_config = json.loads(
        training_config_path.read_text(encoding="utf-8")
    )
    formal_config = formal_eval_config(training_config)
    candidate_reports = []
    selected_report = None
    selected_trace = None
    selected_episode = None
    selected_checkpoint = None
    with tempfile.TemporaryDirectory(prefix="formal_eval_") as tmp:
        eval_dir = Path(tmp)
        (eval_dir / "run_config.json").write_text(
            json.dumps(formal_config, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        context = load_run_context(eval_dir)
        for episode in episodes:
            checkpoint = _actor_path(run_dir, episode)
            if not checkpoint.is_file():
                raise FileNotFoundError(checkpoint)
            report, trace = evaluate_checkpoint(context, checkpoint)
            public = _public_report(report, episode)
            candidate_reports.append(public)
            key = selection_key(report)
            if (
                selected_report is None
                or key < selection_key(selected_report)
            ):
                selected_report = public
                selected_trace = trace
                selected_episode = episode
                selected_checkpoint = checkpoint
    assert selected_report is not None
    assert selected_trace is not None
    assert selected_episode is not None
    assert selected_checkpoint is not None

    formal_root = run_dir / "formal_eval"
    candidate_root = formal_root / "candidates"
    formal_root.mkdir(parents=True, exist_ok=True)
    for public in candidate_reports:
        episode_dir = candidate_root / f"ep{public['episode']:04d}"
        episode_dir.mkdir(parents=True, exist_ok=True)
        (episode_dir / "metrics.json").write_text(
            json.dumps(public, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    np.savez_compressed(
        formal_root / "eval_best_trajectory.npz",
        **selected_trace,
    )
    internal_history_path = run_dir / "eval_history.json"
    internal_history_backup = (
        formal_root / "eval_history_halfstep_internal.json"
    )
    if internal_history_path.is_file() and not internal_history_backup.exists():
        shutil.copy2(internal_history_path, internal_history_backup)
    internal_actor = (
        run_dir
        / "models"
        / "td3_bc_td3_actoreval_best.pth"
    )
    internal_actor_backup = (
        formal_root
        / "td3_bc_td3_actoreval_best_halfstep_internal.pth"
    )
    if internal_actor.is_file() and not internal_actor_backup.exists():
        shutil.copy2(internal_actor, internal_actor_backup)
    shutil.copy2(selected_checkpoint, internal_actor)
    shutil.copy2(
        selected_checkpoint,
        formal_root / "td3_bc_td3_actoreval_best.pth",
    )

    formal_history = {
        "evaluation_protocol": PROTOCOL.as_dict(),
        "training_protocol_version": training_config.get(
            "protocol_version"
        ),
        "candidate_episodes": list(episodes),
        "eval_best": selected_report,
        "history": candidate_reports,
        "selected_actor_source": str(selected_checkpoint.resolve()),
    }
    (formal_root / "eval_history.json").write_text(
        json.dumps(formal_history, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    internal_history_path.write_text(
        json.dumps(
            {
                "eval_best": selected_report,
                "history": candidate_reports,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    return {
        "profile_id": profile.profile_id,
        "run_dir": str(run_dir.resolve()),
        "training_protocol_version": training_config.get(
            "protocol_version"
        ),
        "evaluation_protocol_version": PROTOCOL.version,
        "evaluation_delta_t_s": PROTOCOL.delta_t_s,
        "evaluation_horizon_steps": PROTOCOL.horizon_steps,
        "selected_episode": selected_episode,
        "selected_metrics": selected_report,
        "candidates": candidate_reports,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-root",
        type=Path,
        default=DEFAULT_RUN_ROOT,
    )
    parser.add_argument(
        "--profiles",
        nargs="+",
        default=None,
    )
    args = parser.parse_args()
    run_root = args.run_root.resolve()
    profiles = list(training_profiles_for_level(LEVEL))
    if args.profiles:
        selected = set(args.profiles)
        profiles = [
            profile
            for profile in profiles
            if profile.profile_id in selected
        ]
        missing = selected - {profile.profile_id for profile in profiles}
        if missing:
            raise ValueError(f"unknown profiles: {sorted(missing)}")
    episodes = _candidate_episodes()
    results = []
    for profile in profiles:
        print(f"Evaluating {profile.profile_id} at episodes {episodes}", flush=True)
        results.append(evaluate_profile(run_root, profile, episodes))
    summary = {
        "schema_version": 1,
        "run_root": str(run_root),
        "level": LEVEL,
        "training_protocol_version": (
            results[0]["training_protocol_version"]
            if results and "training_protocol_version" in results[0]
            else "paper-final-v15-formal-halfstep-0p5s-2000step-v1"
        ),
        "evaluation_protocol": PROTOCOL.as_dict(),
        "candidate_episodes": list(episodes),
        "results": results,
    }
    summary_path = run_root / "formal_evaluation_summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(summary_path)


if __name__ == "__main__":
    main()
