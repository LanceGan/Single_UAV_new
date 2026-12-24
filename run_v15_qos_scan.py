#!/usr/bin/env python3
"""Run the v15 DRM-HO QoS-budget sensitivity scan at 1000 episodes."""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import final_launch_profiles as launch_profiles_v14
from final_launch_profiles_v15 import (
    DRM_HO_V15_PROFILE,
    navigation_cli_args,
    profile_metadata,
    reward_cli_args,
    sinr_behavior_cli_args,
)
from lookahead_ablation_profiles import (
    DATA_LEVELS,
    EXPECTED_PAYLOADS_MB,
    FROZEN_PRIGA_ORDERS,
)
from qos_scan import QOS_BUDGETS_S, schedule_for_qos
from simulation_protocol_v15 import PROTOCOL_V15
from training_config import build_output_paths


ROOT = Path(__file__).resolve().parent
SCHEMA_VERSION = "drm-qos-scan-v15-1000ep-v1"
EPISODES = 1000
EVAL_INTERVAL = 25
SEED = int(PROTOCOL_V15.training_seed)
DEFAULT_OUTPUT_ROOT = (
    ROOT
    / "journal_results"
    / "e5-official-v15-drm-qos-scan-1000ep-v1"
)
REQUIRED_COMPLETION_FILES = (
    "run_config.json",
    "eval_history.json",
    "training_history.npz",
)


@dataclass(frozen=True)
class ScanJob:
    job_id: str
    qos_budget_s: float
    level: str
    episodes: int
    eval_interval: int
    seed: int
    order: tuple[int, ...]
    output: Path
    run_dir: Path
    command: tuple[str, ...]
    outage_risk_weight: float
    contiguous_outage_weight: float
    qos_violation_penalty: float
    feasible_completion_reward: float
    infeasible_completion_penalty: float
    scale: float


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _map_hashes() -> dict[str, str]:
    directory = Path(PROTOCOL_V15.map_directory)
    return {
        name: _sha256(directory / name)
        for name in ("RadioMap_G2A.npz", "RadioMap_A2G.npz")
    }


def _scheduled_profile(qos_budget_s):
    schedule = schedule_for_qos(qos_budget_s)
    return (
        replace(
            DRM_HO_V15_PROFILE,
            name=f"drm_ho_v15_qos{schedule.qos_budget_s:g}",
            outage_risk_weight=schedule.outage_risk_weight,
            contiguous_outage_weight=schedule.contiguous_outage_weight,
        ),
        schedule,
    )


def _replace_option(command, flag: str, value: str):
    result = list(command)
    try:
        index = result.index(flag)
    except ValueError as error:
        raise ValueError(f"command is missing {flag}") from error
    result[index + 1] = str(value)
    return result


def _build_command(
    *,
    qos_budget_s: float,
    level: str,
    output_root: Path,
    python: str,
    episodes: int,
    eval_interval: int,
    device: str,
) -> list[str]:
    profile, schedule = _scheduled_profile(qos_budget_s)
    command = [
        python,
        str(ROOT / "Train_SINR.py"),
        "--protocol_mode",
        "final",
        "--data_level",
        level,
        "--episodes",
        str(int(episodes)),
        "--total_steps",
        str(PROTOCOL_V15.horizon_steps),
        "--outage_max_s",
        f"{schedule.qos_budget_s:g}",
        "--qos_enforcement",
        "continue",
        "--seed",
        str(SEED),
        "--eval_interval",
        str(int(eval_interval)),
        "--gamma",
        str(PROTOCOL_V15.gamma),
        "--order",
        ",".join(str(node) for node in FROZEN_PRIGA_ORDERS[level]),
        "--output_root",
        str(output_root),
        *sinr_behavior_cli_args(profile),
        *navigation_cli_args(profile),
        *reward_cli_args(profile),
        "--qos_violation_penalty",
        str(float(schedule.qos_violation_penalty)),
        "--feasible_completion_reward",
        str(float(schedule.feasible_completion_reward)),
        "--infeasible_completion_penalty",
        str(float(schedule.infeasible_completion_penalty)),
        "--allow_qos_budget_override",
        "--device",
        device,
    ]
    return _replace_option(
        command,
        "--outage_risk_weight",
        str(float(schedule.outage_risk_weight)),
    )


def build_jobs(
    *,
    output_root: Path,
    python: str = sys.executable,
    qos_budgets=QOS_BUDGETS_S,
    levels=DATA_LEVELS,
    episodes: int = EPISODES,
    eval_interval: int = EVAL_INTERVAL,
    device: str = "cpu",
) -> list[ScanJob]:
    output_root = Path(output_root).resolve()
    if int(episodes) <= 0 or int(eval_interval) <= 0:
        raise ValueError("episodes and eval_interval must be positive")
    jobs = []
    for qos_budget_s in qos_budgets:
        schedule = schedule_for_qos(qos_budget_s)
        qos_tag = f"qos{schedule.qos_budget_s:g}"
        base = output_root / qos_tag / "drm_ho"
        for level in levels:
            paths = build_output_paths(
                base,
                level,
                DRM_HO_V15_PROFILE.algorithm,
                variant=DRM_HO_V15_PROFILE.variant,
            )
            command = _build_command(
                qos_budget_s=schedule.qos_budget_s,
                level=level,
                output_root=base,
                python=python,
                episodes=int(episodes),
                eval_interval=int(eval_interval),
                device=device,
            )
            jobs.append(
                ScanJob(
                    job_id=f"{qos_tag}/{level}",
                    qos_budget_s=float(schedule.qos_budget_s),
                    level=level,
                    episodes=int(episodes),
                    eval_interval=int(eval_interval),
                    seed=SEED,
                    order=FROZEN_PRIGA_ORDERS[level],
                    output=base.resolve(),
                    run_dir=paths["root"].resolve(),
                    command=tuple(command),
                    outage_risk_weight=float(
                        schedule.outage_risk_weight
                    ),
                    contiguous_outage_weight=float(
                        schedule.contiguous_outage_weight
                    ),
                    qos_violation_penalty=float(
                        schedule.qos_violation_penalty
                    ),
                    feasible_completion_reward=float(
                        schedule.feasible_completion_reward
                    ),
                    infeasible_completion_penalty=float(
                        schedule.infeasible_completion_penalty
                    ),
                    scale=float(schedule.scale),
                )
            )
    return jobs


def build_manifest(jobs: list[ScanJob], *, device: str) -> dict:
    source_files = (
        "World.py",
        "Train_SINR.py",
        "evaluate_policy.py",
        "final_launch_profiles_v15.py",
        "qos_scan.py",
        "run_v15_qos_scan.py",
        "simulation_protocol_v15.py",
        "simulation_protocol_v15_config.py",
    )
    return {
        "schema": SCHEMA_VERSION,
        "protocol_version": PROTOCOL_V15.version,
        "protocol": PROTOCOL_V15.as_dict(),
        "seed": SEED,
        "episodes": jobs[0].episodes if jobs else EPISODES,
        "eval_interval": (
            jobs[0].eval_interval if jobs else EVAL_INTERVAL
        ),
        "qos_budgets_s": sorted({job.qos_budget_s for job in jobs}),
        "default_reference": {
            "qos_budget_s": 5.0,
            "source": (
                "Official v15 end-to-end DRM-HO results at the matching "
                "data level"
            ),
            "episodes": PROTOCOL_V15.training_episodes,
        },
        "base_profile": profile_metadata(DRM_HO_V15_PROFILE),
        "payloads_mb_by_level": {
            level: list(EXPECTED_PAYLOADS_MB[level])
            for level in DATA_LEVELS
        },
        "inspection_orders_by_level": {
            level: list(FROZEN_PRIGA_ORDERS[level])
            for level in DATA_LEVELS
        },
        "budget_note": (
            "Q={2,4,6,8,10} x three levels are trained for 1000 episodes "
            "each; Q=5 reuses the official v15 E5 DRM-HO result."
        ),
        "device": device,
        "code_files_sha256": {
            name: _sha256(ROOT / name) for name in source_files
        },
        "map_hashes": _map_hashes(),
        "jobs": [
            {
                **asdict(job),
                "output": str(job.output),
                "run_dir": str(job.run_dir),
                "command": list(job.command),
            }
            for job in jobs
        ],
    }


def _read_json(path: Path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError, json.JSONDecodeError):
        return None


def inspect_existing_job(job: ScanJob) -> dict:
    missing = [
        str(job.run_dir / name)
        for name in REQUIRED_COMPLETION_FILES
        if not (job.run_dir / name).is_file()
    ]
    checkpoint = (
        job.run_dir
        / "models"
        / "td3_bc_td3_actoreval_best.pth"
    )
    if not checkpoint.is_file():
        missing.append(str(checkpoint))
    if missing:
        return {
            "status": "missing" if not job.run_dir.exists() else "incomplete",
            "missing": missing,
        }
    config = _read_json(job.run_dir / "run_config.json")
    history = _read_json(job.run_dir / "eval_history.json")
    if not isinstance(config, dict) or not isinstance(history, dict):
        return {"status": "invalid_json", "missing": []}
    profile, schedule = _scheduled_profile(job.qos_budget_s)
    config_ok = (
        config.get("protocol_version") == PROTOCOL_V15.version
        and config.get("protocol_mode") == "final"
        and config.get("data_level") == job.level
        and config.get("payloads_mb")
        == PROTOCOL_V15.payloads(job.level).tolist()
        and config.get("order") == list(job.order)
        and int(config.get("episodes", -1)) == job.episodes
        and int(config.get("eval_interval", -1)) == job.eval_interval
        and int(config.get("seed", -1)) == SEED
        and int(config.get("state_dim", -1)) == 12
        and math.isclose(
            float(config.get("outage_max_s", -1.0)),
            float(schedule.qos_budget_s),
            rel_tol=0.0,
            abs_tol=1e-12,
        )
        and bool(config.get("allow_qos_budget_override")) is True
        and math.isclose(
            float(config.get("outage_risk_weight", -1.0)),
            float(schedule.outage_risk_weight),
            rel_tol=0.0,
            abs_tol=1e-12,
        )
        and math.isclose(
            float(config.get("qos_violation_penalty", -1.0)),
            float(schedule.qos_violation_penalty),
            rel_tol=0.0,
            abs_tol=1e-12,
        )
        and math.isclose(
            float(config.get("feasible_completion_reward", -1.0)),
            float(schedule.feasible_completion_reward),
            rel_tol=0.0,
            abs_tol=1e-12,
        )
        and math.isclose(
            float(config.get("infeasible_completion_penalty", -1.0)),
            float(schedule.infeasible_completion_penalty),
            rel_tol=0.0,
            abs_tol=1e-12,
        )
        and config.get("map_hashes") == _map_hashes()
        and config.get("preflight_success") is True
        and launch_profiles_v14.run_config_matches_profile(
            config,
            profile,
        )
    )
    if not config_ok:
        return {"status": "config_mismatch", "missing": []}
    entries = history.get("history") or []
    if (
        not entries
        or int(entries[-1].get("episode", -1)) != job.episodes
        or not history.get("eval_best")
    ):
        return {"status": "incomplete_evaluation", "missing": []}
    return {"status": "complete", "missing": []}


def _acquire_output_lock(output_root: Path) -> Path:
    output_root.mkdir(parents=True, exist_ok=True)
    lock = output_root / ".queue.lock"
    try:
        lock.mkdir()
    except FileExistsError:
        owner = _read_json(lock / "owner.json") or {}
        try:
            pid = int(owner.get("pid", -1))
            if pid > 0:
                os.kill(pid, 0)
        except (ProcessLookupError, ValueError, TypeError):
            pid = -1
        if pid > 0:
            raise RuntimeError(
                f"another QoS scan is running for {output_root} (pid {pid})"
            )
        shutil.rmtree(lock)
        lock.mkdir()
    (lock / "owner.json").write_text(
        json.dumps(
            {"pid": os.getpid(), "started_at_unix": time.time()},
            indent=2,
        ),
        encoding="utf-8",
    )
    return lock


def _release_output_lock(lock: Path) -> None:
    owner = _read_json(lock / "owner.json") or {}
    if int(owner.get("pid", -1)) == os.getpid() and lock.exists():
        shutil.rmtree(lock)


def _result_for_job(job: ScanJob, returncode: int, elapsed_s: float) -> dict:
    result = {
        "job_id": job.job_id,
        "qos_budget_s": job.qos_budget_s,
        "level": job.level,
        "episodes": job.episodes,
        "output": str(job.run_dir),
        "returncode": int(returncode),
        "elapsed_s": float(elapsed_s),
        "scale": job.scale,
    }
    history = _read_json(job.run_dir / "eval_history.json") or {}
    best = history.get("eval_best") or {}
    if best:
        result.update(
            {
                "eval_best_episode": best.get("episode"),
                "mission_complete": best.get("mission_complete"),
                "qos_feasible": best.get("qos_feasible"),
                "visited_inspection_points": best.get(
                    "visited_inspection_points"
                ),
                "uploaded_mb": best.get("uploaded_mb"),
                "task_time_s": best.get("task_time_s"),
                "transmission_delay_s": best.get(
                    "transmission_delay_s"
                ),
                "outage_time_s": best.get("outage_time_s"),
                "mean_upload_rate_mb_s": best.get(
                    "mean_upload_rate_mb_s"
                ),
            }
        )
    return result


def _write_summary(results: list[dict], output_root: Path) -> None:
    output_root.mkdir(parents=True, exist_ok=True)
    ordered = sorted(
        results,
        key=lambda item: (float(item["qos_budget_s"]), item["level"]),
    )
    (output_root / "scan_summary.json").write_text(
        json.dumps(
            {
                "schema": SCHEMA_VERSION,
                "protocol_version": PROTOCOL_V15.version,
                "results": ordered,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    fields = (
        "job_id",
        "qos_budget_s",
        "level",
        "episodes",
        "returncode",
        "elapsed_s",
        "eval_best_episode",
        "mission_complete",
        "qos_feasible",
        "visited_inspection_points",
        "uploaded_mb",
        "task_time_s",
        "transmission_delay_s",
        "outage_time_s",
        "mean_upload_rate_mb_s",
        "scale",
        "output",
    )
    with (output_root / "scan_summary.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for result in ordered:
            writer.writerow({key: result.get(key) for key in fields})


def _execute(job: ScanJob) -> dict:
    job.run_dir.mkdir(parents=True, exist_ok=True)
    log_path = job.run_dir / "stdout.log"
    env = os.environ.copy()
    env.update(
        {
            "SIMULATION_PROTOCOL_VERSION": "v15",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "VECLIB_MAXIMUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
            "PYTHONUNBUFFERED": "1",
        }
    )
    started = time.time()
    with log_path.open("a", encoding="utf-8") as stream:
        stream.write("$ " + " ".join(job.command) + "\n")
        stream.flush()
        result = subprocess.run(
            job.command,
            cwd=ROOT,
            stdout=stream,
            stderr=subprocess.STDOUT,
            text=True,
            env=env,
        )
    inspection = inspect_existing_job(job)
    row = _result_for_job(
        job,
        result.returncode,
        time.time() - started,
    )
    row.update(
        {
            "completed": (
                result.returncode == 0
                and inspection["status"] == "complete"
            ),
            "completion_status": inspection["status"],
            "missing_artifacts": inspection["missing"],
            "log": str(log_path),
        }
    )
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument(
        "--qos-budget",
        action="append",
        type=float,
        help="positive QoS budget in seconds; repeat to select several",
    )
    parser.add_argument(
        "--levels",
        nargs="+",
        choices=DATA_LEVELS,
        default=list(DATA_LEVELS),
    )
    parser.add_argument("--episodes", type=int, default=EPISODES)
    parser.add_argument(
        "--eval-interval",
        type=int,
        default=EVAL_INTERVAL,
    )
    parser.add_argument("--parallel", type=int, default=8)
    parser.add_argument(
        "--device",
        choices=("cpu", "cuda", "mps"),
        default="cpu",
    )
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    if args.parallel <= 0:
        raise ValueError("parallel must be positive")
    qos_budgets = tuple(args.qos_budget or QOS_BUDGETS_S)
    if any(float(value) <= 0.0 for value in qos_budgets):
        raise ValueError("QoS budgets must be positive")
    output_root = args.output_root.resolve()
    jobs = build_jobs(
        output_root=output_root,
        python=args.python,
        qos_budgets=qos_budgets,
        levels=tuple(args.levels),
        episodes=args.episodes,
        eval_interval=args.eval_interval,
        device=args.device,
    )
    manifest = build_manifest(jobs, device=args.device)
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "scan_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    if args.plan_only:
        print(json.dumps(manifest, indent=2, ensure_ascii=False))
        return

    states = {job.job_id: inspect_existing_job(job) for job in jobs}
    blocked = {
        job_id: state
        for job_id, state in states.items()
        if state["status"] not in ("missing", "complete")
    }
    if blocked:
        raise RuntimeError(
            "incomplete or mismatched QoS scan outputs require manual "
            f"cleanup or a new --output-root: {blocked}"
        )
    pending = [
        job for job in jobs if states[job.job_id]["status"] != "complete"
    ]
    completed_rows = [
        {
            **_result_for_job(job, 0, 0.0),
            "completed": True,
            "completion_status": "complete",
            "missing_artifacts": [],
        }
        for job in jobs
        if states[job.job_id]["status"] == "complete"
    ]
    if not pending:
        _write_summary(completed_rows, output_root)
        print(output_root / "scan_summary.json")
        return

    lock = _acquire_output_lock(output_root)
    results = list(completed_rows)
    try:
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=int(args.parallel)
        ) as pool:
            futures = {
                pool.submit(_execute, job): job for job in pending
            }
            for future in concurrent.futures.as_completed(futures):
                row = future.result()
                results.append(row)
                _write_summary(results, output_root)
                print(json.dumps(row), flush=True)
    finally:
        _release_output_lock(lock)
    _write_summary(results, output_root)
    (output_root / "run_results.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    failed = [item for item in results if not item.get("completed")]
    if failed:
        raise SystemExit(json.dumps(failed, indent=2))
    print(output_root / "scan_summary.json")


if __name__ == "__main__":
    main()
