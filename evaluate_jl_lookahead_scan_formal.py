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
from jl_lookahead_scan_profiles import (
    DATA_LEVELS,
    DEFAULT_J,
    DEFAULT_L,
    profiles_for_level,
    training_profiles_for_level,
)
from simulation_protocol import PROTOCOL


ROOT = Path(__file__).resolve().parent
LEVEL = "high"
DEFAULT_RUN_ROOTS = {
    level: (
        ROOT
        / "journal_results"
        / f"jl-lookahead-scan-v15-{level}-halfstep-100ep-v1"
    )
    for level in DATA_LEVELS
}
DEFAULT_RUN_ROOT = DEFAULT_RUN_ROOTS[LEVEL]
E2E_REFERENCE_SUMMARY = (
    ROOT
    / "journal_results"
    / "e5-official-v15-e2e-v14-baseline-orders-v1"
    / "summary.json"
)
EVAL_INTERVAL = 25
EPISODES = 100
DEFAULT_PROFILE_ID = f"J{DEFAULT_J}_L{DEFAULT_L}"
E2E_LOOKAHEAD_MODE = {
    "low": "Lookahead-On",
    "medium": "Lookahead-On",
    "high": "Lookahead-Off",
}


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


def e2e_reference_report(level: str = LEVEL) -> dict:
    if level not in DATA_LEVELS:
        raise ValueError(f"unsupported data level: {level!r}")
    payload = json.loads(
        E2E_REFERENCE_SUMMARY.read_text(encoding="utf-8")
    )
    selection = payload.get("drm_ho_selection") or {}
    expected_mode = E2E_LOOKAHEAD_MODE[level]
    if selection.get(level) != expected_mode:
        raise ValueError(
            f"current E2E {level.capitalize()} reference is expected to be "
            f"{expected_mode}"
        )
    record = next(
        (
            item
            for item in payload["records"]
            if item.get("method_id") == "drm_ho"
            and item.get("level") == level
        ),
        None,
    )
    if record is None:
        raise ValueError(f"missing DRM-HO E2E reference for {level!r}")
    return {
        "episode": None,
        "source_kind": "current_v15_e2e_reference",
        "lookahead_mode": expected_mode,
        "source_eval_best_episode": record.get("eval_best_episode"),
        "success": bool(record["success"]),
        "mission_complete": bool(record["mission_complete"]),
        "qos_feasible": bool(record["qos_feasible"]),
        "constraint_satisfied": bool(record["qos_feasible"]),
        "outage_budget_exceeded": not bool(record["qos_feasible"]),
        "termination_reason": record.get("termination_reason"),
        "visited_inspection_points": int(
            record["visited_inspection_points"]
        ),
        "expected_inspection_points": 8,
        "uploaded_mb": float(record["uploaded_mb"]),
        "expected_upload_mb": float(record["expected_upload_mb"]),
        "task_time_s": float(record["task_time_s"]),
        "transmission_delay_s": float(record["transmission_delay_s"]),
        "outage_time_s": float(record["max_contiguous_outage_s"]),
        "max_contiguous_outage_s": float(
            record["max_contiguous_outage_s"]
        ),
        "outage_limit_s": 5.0,
        "mean_upload_rate_mb_s": float(
            record["mean_upload_rate_mb_s"]
        ),
        "mean_uplink_rate_all_samples_mb_s": float(
            record["mean_uplink_rate_all_samples_mb_s"]
        ),
        "source": record["source"],
        "source_summary": str(E2E_REFERENCE_SUMMARY.resolve()),
    }


def e2e_high_reference_report() -> dict:
    return e2e_reference_report("high")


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


def evaluate_profile(
    run_root: Path,
    profile,
    episodes: tuple[int, ...],
    *,
    level: str = LEVEL,
    eval_best_only: bool = False,
) -> dict:
    if level not in DATA_LEVELS:
        raise ValueError(f"unsupported data level: {level!r}")
    run_dir = (
        run_root
        / profile.profile_id
        / "paper_lookahead"
        / level
        / "td3_bc"
    )
    if eval_best_only and profile.profile_id == DEFAULT_PROFILE_ID:
        reference = e2e_reference_report(level)
        if profile.training_required:
            formal_root = run_dir / "formal_eval_eval_best_only"
        else:
            formal_root = (
                run_root
                / profile.profile_id
                / "e2e_reference"
                / level
                / "formal_eval_eval_best_only"
            )
        formal_root.mkdir(parents=True, exist_ok=True)
        (formal_root / "metrics.json").write_text(
            json.dumps(reference, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        training_config_path = run_dir / "run_config.json"
        training_protocol_version = None
        if training_config_path.is_file():
            training_config = json.loads(
                training_config_path.read_text(encoding="utf-8")
            )
            training_protocol_version = training_config.get(
                "protocol_version"
            )
        return {
            "profile_id": profile.profile_id,
            "run_dir": str(run_dir.resolve()),
            "artifact_dir": str(formal_root.resolve()),
            "training_protocol_version": training_protocol_version,
            "evaluation_protocol_version": PROTOCOL.version,
            "evaluation_delta_t_s": PROTOCOL.delta_t_s,
            "evaluation_horizon_steps": PROTOCOL.horizon_steps,
            "source_eval_best_episode": reference.get(
                "source_eval_best_episode"
            ),
            "source_kind": "current_v15_e2e_reference",
            "lookahead_mode": reference["lookahead_mode"],
            "selected_episode": None,
            "selected_metrics": reference,
            "candidates": [],
        }
    training_config_path = run_dir / "run_config.json"
    if not training_config_path.is_file():
        raise FileNotFoundError(training_config_path)
    training_config = json.loads(
        training_config_path.read_text(encoding="utf-8")
    )
    if not profile.training_required:
        raise ValueError(
            f"{profile.profile_id} is reference-only for {level}; "
            "run with --eval-best-only"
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
        if eval_best_only:
            internal_history = json.loads(
                (run_dir / "eval_history.json").read_text(
                    encoding="utf-8"
                )
            )
            internal_best = internal_history.get("eval_best") or {}
            checkpoint = (
                run_dir
                / "models"
                / "td3_bc_td3_actoreval_best.pth"
            )
            if not checkpoint.is_file():
                raise FileNotFoundError(checkpoint)
            episode = int(internal_best.get("episode", -1))
            report, trace = evaluate_checkpoint(context, checkpoint)
            public = _public_report(report, episode)
            public["source_eval_best_episode"] = episode
            candidate_reports.append(public)
            selected_report = public
            selected_trace = trace
            selected_episode = episode
            selected_checkpoint = checkpoint
        else:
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

    formal_root = run_dir / (
        "formal_eval_eval_best_only" if eval_best_only else "formal_eval"
    )
    candidate_root = formal_root / "candidates"
    formal_root.mkdir(parents=True, exist_ok=True)
    for public in candidate_reports:
        episode_dir = candidate_root / f"ep{public['episode']:04d}"
        episode_dir.mkdir(parents=True, exist_ok=True)
        (episode_dir / "metrics.json").write_text(
            json.dumps(public, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    np.savez_compressed(formal_root / "eval_best_trajectory.npz", **selected_trace)
    if eval_best_only:
        return {
            "profile_id": profile.profile_id,
            "run_dir": str(run_dir.resolve()),
            "training_protocol_version": training_config.get(
                "protocol_version"
            ),
            "evaluation_protocol_version": PROTOCOL.version,
            "evaluation_delta_t_s": PROTOCOL.delta_t_s,
            "evaluation_horizon_steps": PROTOCOL.horizon_steps,
            "source_eval_best_episode": selected_episode,
            "source_kind": "original_halfstep_eval_best_reevaluated_v15_formal",
            "lookahead_mode": "Lookahead-On",
            "selected_episode": selected_episode,
            "selected_metrics": selected_report,
            "candidates": candidate_reports,
        }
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
        "--level",
        choices=DATA_LEVELS,
        default=LEVEL,
    )
    parser.add_argument(
        "--run-root",
        type=Path,
        default=None,
    )
    parser.add_argument(
        "--profiles",
        nargs="+",
        default=None,
    )
    parser.add_argument(
        "--eval-best-only",
        action="store_true",
        help="evaluate only the original saved eval_best actor of each run",
    )
    args = parser.parse_args()
    run_root = (
        args.run_root
        if args.run_root is not None
        else DEFAULT_RUN_ROOTS[args.level]
    ).resolve()
    profiles = list(
        profiles_for_level(args.level)
        if args.eval_best_only
        else training_profiles_for_level(args.level)
    )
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
        results.append(
            evaluate_profile(
                run_root,
                profile,
                episodes,
                level=args.level,
                eval_best_only=args.eval_best_only,
            )
        )
    summary = {
        "schema_version": 1,
        "run_root": str(run_root),
        "level": args.level,
        "evaluation_mode": (
            "original_eval_best_only"
            if args.eval_best_only
            else "candidate_episode_sweep"
        ),
        "training_protocol_version": (
            results[0]["training_protocol_version"]
            if results and results[0].get("training_protocol_version")
            else "paper-final-v15-formal-halfstep-0p5s-2000step-v1"
        ),
        "evaluation_protocol": PROTOCOL.as_dict(),
        "candidate_episodes": (
            [] if args.eval_best_only else list(episodes)
        ),
        "results": results,
    }
    summary_path = run_root / (
        "formal_eval_best_only_summary.json"
        if args.eval_best_only
        else "formal_evaluation_summary.json"
    )
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(summary_path)


if __name__ == "__main__":
    main()
