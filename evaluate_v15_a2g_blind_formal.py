#!/usr/bin/env python3
"""Re-rank V15 half-step A2G-blind actors with the V15 formal protocol.

Training uses the V15 formal configuration with only the slot duration changed
to 0.5 s and the episode horizon changed to 2000 steps.  Candidate actors are
then evaluated deterministically under the original V15 formal protocol
(0.1 s slots, 10000 steps) and selected with the standard objective ranking.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import shutil
import tempfile
from pathlib import Path

os.environ["SIMULATION_PROTOCOL_VERSION"] = "v15"

import evaluate_policy as evaluation_module
import numpy as np
from evaluate_policy import (
    evaluate_checkpoint,
    load_run_context,
    selection_key,
)
from simulation_protocol_v15 import PROTOCOL_V15


PROTOCOL = PROTOCOL_V15


def _assert_formal_evaluation_runtime() -> None:
    """Fail closed if evaluate_policy was imported under another protocol."""
    if evaluation_module.PROTOCOL.version != PROTOCOL.version:
        raise RuntimeError(
            "formal evaluation modules must import the frozen V15 protocol"
        )


ROOT = Path(__file__).resolve().parent
RUN_LABEL = "drm_ho_v15_a2g_blind"
LEVELS = ("low", "medium", "high")
EVAL_INTERVAL = 25
EPISODES = int(PROTOCOL.training_episodes)
DEFAULT_RUN_ROOT = (
    ROOT
    / "journal_results"
    / "e5-official-v15-a2g-blind-halfstep-3000ep-v1"
)


def formal_eval_config(training_config: dict) -> dict:
    """Return a V15-formal evaluation config for a compatible trained actor."""
    config = copy.deepcopy(training_config)
    config["protocol"] = PROTOCOL.as_dict()
    config["protocol_version"] = PROTOCOL.version
    config["total_steps"] = PROTOCOL.horizon_steps
    config["delta_t_s"] = PROTOCOL.delta_t_s
    config["dist_max"] = PROTOCOL.world_speed_max
    return config


def candidate_episodes(
    *,
    episodes: int = EPISODES,
    eval_interval: int = EVAL_INTERVAL,
) -> tuple[int, ...]:
    episodes = int(episodes)
    eval_interval = int(eval_interval)
    if episodes <= 0 or eval_interval <= 0:
        raise ValueError("episodes and eval_interval must be positive")
    candidates = tuple(range(eval_interval, episodes + 1, eval_interval))
    if not candidates or candidates[-1] != episodes:
        raise ValueError(
            "episodes must be divisible by eval_interval so the final actor "
            "is included in formal selection"
        )
    return candidates


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _run_dir(run_root: Path, level: str) -> Path:
    return (
        Path(run_root)
        / RUN_LABEL
        / "paper_lookahead"
        / level
        / "td3_bc"
    )


def _actor_path(run_dir: Path, episode: int) -> Path:
    return run_dir / "models" / f"td3_bc_td3_actor{episode}.pth"


def _public_report(report: dict, episode: int) -> dict:
    return {
        "episode": int(episode),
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


def _read_cached_candidate(
    path: Path,
    *,
    episode: int,
    checkpoint_sha256: str,
) -> dict | None:
    if not path.is_file():
        return None
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, json.JSONDecodeError):
        return None
    if (
        int(report.get("episode", -1)) != int(episode)
        or report.get("checkpoint_sha256") != checkpoint_sha256
        or report.get("evaluation_protocol_version") != PROTOCOL.version
    ):
        return None
    return report


def evaluate_level(
    run_root: Path,
    *,
    level: str,
    episodes: int = EPISODES,
    eval_interval: int = EVAL_INTERVAL,
) -> dict:
    _assert_formal_evaluation_runtime()
    if level not in LEVELS:
        raise ValueError(f"unsupported data level: {level!r}")
    run_dir = _run_dir(Path(run_root).resolve(), level)
    training_config_path = run_dir / "run_config.json"
    if not training_config_path.is_file():
        raise FileNotFoundError(training_config_path)
    training_config = json.loads(
        training_config_path.read_text(encoding="utf-8")
    )
    if (
        training_config.get("a2g_blind") is not True
        or training_config.get("variant") != "paper_lookahead"
    ):
        raise ValueError(
            "the formal evaluator only accepts V15 paper_lookahead "
            "A2G-blind runs"
        )
    formal_config = formal_eval_config(training_config)
    candidates = candidate_episodes(
        episodes=episodes,
        eval_interval=eval_interval,
    )

    formal_root = run_dir / "formal_eval"
    candidate_root = formal_root / "candidates"
    formal_root.mkdir(parents=True, exist_ok=True)
    candidate_root.mkdir(parents=True, exist_ok=True)

    candidate_reports = []
    selected_report = None
    selected_full_report = None
    selected_trace = None
    selected_episode = None
    selected_checkpoint = None
    with tempfile.TemporaryDirectory(prefix=f"a2g_blind_formal_{level}_") as tmp:
        eval_dir = Path(tmp)
        (eval_dir / "run_config.json").write_text(
            json.dumps(formal_config, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        context = load_run_context(eval_dir)
        for episode in candidates:
            checkpoint = _actor_path(run_dir, episode)
            if not checkpoint.is_file():
                raise FileNotFoundError(checkpoint)
            checkpoint_sha256 = _sha256(checkpoint)
            episode_dir = candidate_root / f"ep{episode:04d}"
            episode_dir.mkdir(parents=True, exist_ok=True)
            metrics_path = episode_dir / "metrics.json"
            cached = _read_cached_candidate(
                metrics_path,
                episode=episode,
                checkpoint_sha256=checkpoint_sha256,
            )
            if cached is None:
                report, trace = evaluate_checkpoint(context, checkpoint)
                cached = {
                    **_public_report(report, episode),
                    "checkpoint_sha256": checkpoint_sha256,
                    "evaluation_protocol_version": PROTOCOL.version,
                }
                metrics_path.write_text(
                    json.dumps(cached, indent=2, ensure_ascii=False) + "\n",
                    encoding="utf-8",
                )
            else:
                trace = None
            candidate_reports.append(cached)
            if (
                selected_report is None
                or selection_key(cached) < selection_key(selected_report)
            ):
                selected_report = cached
                selected_full_report = report if trace is not None else None
                selected_trace = trace
                selected_episode = episode
                selected_checkpoint = checkpoint

    assert selected_report is not None
    assert selected_episode is not None
    assert selected_checkpoint is not None

    # If the selected actor came from a cached candidate, replay only that
    # checkpoint to persist the full report and trajectory.
    if selected_trace is None or selected_full_report is None:
        with tempfile.TemporaryDirectory(
            prefix=f"a2g_blind_formal_best_{level}_"
        ) as tmp:
            eval_dir = Path(tmp)
            (eval_dir / "run_config.json").write_text(
                json.dumps(formal_config, indent=2, ensure_ascii=False),
                encoding="utf-8",
            )
            context = load_run_context(eval_dir)
            full_report, selected_trace = evaluate_checkpoint(
                context,
                selected_checkpoint,
            )
    else:
        full_report = selected_full_report

    selected_public = _public_report(full_report, selected_episode)
    selected_public["checkpoint_sha256"] = _sha256(selected_checkpoint)
    np.savez_compressed(
        formal_root / "eval_best_trajectory.npz",
        **selected_trace,
    )
    (formal_root / "metrics.json").write_text(
        json.dumps(full_report, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (formal_root / "run_config.json").write_text(
        json.dumps(formal_config, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    # Preserve training-time (half-step) selection artifacts before replacing
    # the top-level best actor/history with the formal-protocol selection.
    internal_history = run_dir / "eval_history.json"
    internal_history_backup = (
        formal_root / "eval_history_halfstep_internal.json"
    )
    if internal_history.is_file() and not internal_history_backup.exists():
        shutil.copy2(internal_history, internal_history_backup)
    internal_actor = run_dir / "models" / "td3_bc_td3_actoreval_best.pth"
    internal_actor_backup = (
        formal_root / "td3_bc_td3_actoreval_best_halfstep_internal.pth"
    )
    if internal_actor.is_file() and not internal_actor_backup.exists():
        shutil.copy2(internal_actor, internal_actor_backup)
    shutil.copy2(selected_checkpoint, internal_actor)
    shutil.copy2(
        selected_checkpoint,
        formal_root / "td3_bc_td3_actoreval_best.pth",
    )

    formal_history = {
        "training_protocol_version": training_config.get("protocol_version"),
        "evaluation_protocol_version": PROTOCOL.version,
        "candidate_episodes": list(candidates),
        "eval_best": {
            **selected_public,
            "source_checkpoint": str(selected_checkpoint.resolve()),
        },
        "history": candidate_reports,
    }
    history_text = json.dumps(
        formal_history,
        indent=2,
        ensure_ascii=False,
    ) + "\n"
    (formal_root / "eval_history.json").write_text(
        history_text,
        encoding="utf-8",
    )
    internal_history.write_text(history_text, encoding="utf-8")
    (formal_root / "provenance.json").write_text(
        json.dumps(
            {
                "level": level,
                "training_protocol_version": training_config.get(
                    "protocol_version"
                ),
                "evaluation_protocol_version": PROTOCOL.version,
                "training_run_dir": str(run_dir.resolve()),
                "selected_episode": selected_episode,
                "selected_checkpoint": str(selected_checkpoint.resolve()),
                "candidate_count": len(candidates),
                "selection_rule": (
                    "standard V15 selection_key: mission completion first, "
                    "then visited points, uploaded payload, QoS feasibility, "
                    "outage excess, and objective T + tau"
                ),
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    return {
        "level": level,
        "run_dir": str(run_dir),
        "training_protocol_version": training_config.get("protocol_version"),
        "evaluation_protocol_version": PROTOCOL.version,
        "selected_episode": selected_episode,
        "selected_metrics": selected_public,
        "candidates": candidate_reports,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=DEFAULT_RUN_ROOT)
    parser.add_argument(
        "--levels",
        nargs="+",
        choices=LEVELS,
        default=list(LEVELS),
    )
    parser.add_argument("--episodes", type=int, default=EPISODES)
    parser.add_argument(
        "--eval-interval",
        type=int,
        default=EVAL_INTERVAL,
    )
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    run_root = args.run_root.resolve()
    candidates = candidate_episodes(
        episodes=args.episodes,
        eval_interval=args.eval_interval,
    )
    plan = {
        "run_root": str(run_root),
        "levels": list(args.levels),
        "evaluation_protocol_version": PROTOCOL.version,
        "evaluation_delta_t_s": PROTOCOL.delta_t_s,
        "evaluation_horizon_steps": PROTOCOL.horizon_steps,
        "candidate_episodes": list(candidates),
        "candidate_count": len(candidates),
        "run_dirs": {
            level: str(_run_dir(run_root, level))
            for level in args.levels
        },
    }
    if args.plan_only:
        print(json.dumps(plan, indent=2, ensure_ascii=False))
        return
    results = []
    for level in args.levels:
        print(
            f"Evaluating formal V15 candidates for A2G-blind {level} "
            f"({len(candidates)} checkpoints)",
            flush=True,
        )
        results.append(
            evaluate_level(
                run_root,
                level=level,
                episodes=args.episodes,
                eval_interval=args.eval_interval,
            )
        )
    summary_path = run_root / "formal_evaluation_summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "run_root": str(run_root),
                "evaluation_protocol": PROTOCOL.as_dict(),
                "candidate_episodes": list(candidates),
                "results": results,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    print(summary_path)


if __name__ == "__main__":
    main()
