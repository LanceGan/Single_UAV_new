#!/usr/bin/env python3
"""Plan and run the DRM-HO J/L sensitivity scan."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from types import SimpleNamespace

from jl_lookahead_scan_profiles import (
    ALL_PROFILES,
    DATA_LEVEL,
    DATA_LEVELS,
    DEFAULT_J,
    DEFAULT_L,
    DEFAULT_REFERENCE_BY_LEVEL,
    EVAL_INTERVAL,
    EXPECTED_PAYLOADS_BY_LEVEL,
    FROZEN_ORDERS_BY_LEVEL,
    J_VALUES,
    L_VALUES,
    PROTOCOL_ICC,
    SCHEMA_VERSION,
    SEED,
    JLScanProfile,
    get_profile,
    profiles_for_level,
    reference_profiles_for_level,
    training_profiles_for_level,
)
from run_v15_icc_reward_curves import (
    DRM_LOOKAHEAD_ON,
    build_commands,
)
from training_config import build_output_paths


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT_ROOT = (
    ROOT
    / "journal_results"
    / "jl-lookahead-scan-icc-style-100ep-v1"
)
REQUIRED_COMPLETION_FILES = (
    "run_config.json",
    "eval_history.json",
    "training_history.npz",
)


@dataclass(frozen=True)
class Job:
    job_id: str
    profile_id: str
    sweep: str
    label: str
    role: str
    lookahead_directions: int
    lookahead_samples: int
    map_neighborhood_steps: int
    max_samples: int
    lookahead_distance_m: float
    angular_spacing_deg: float
    level: str
    episodes: int
    eval_interval: int
    seed: int
    order: tuple[int, ...]
    output_root: Path
    run_dir: Path
    command: tuple[str, ...]


def _replace_option(command, flag: str, value: str):
    result = list(command)
    try:
        index = result.index(flag)
    except ValueError as error:
        raise ValueError(f"command is missing {flag}") from error
    if index + 1 >= len(result):
        raise ValueError(f"command option {flag} has no value")
    result[index + 1] = str(value)
    return result


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def build_command(
    *,
    profile: JLScanProfile,
    level: str = DATA_LEVEL,
    output_root: Path,
    python: str,
    episodes: int,
    eval_interval: int,
    device: str,
) -> list[str]:
    """Reuse the canonical ICC-style DRM-HO command and vary only J/L."""
    canonical_args = SimpleNamespace(
        level=level,
        episodes=int(episodes),
        seed=SEED,
        device=device,
        eval_interval=int(eval_interval),
        preflight_only=False,
        allow_preflight_failure=False,
    )
    command = list(
        build_commands(canonical_args, Path(output_root))[DRM_LOOKAHEAD_ON]
    )
    command[0] = str(python)
    command = _replace_option(
        command,
        "--map_neighborhood_steps",
        str(profile.lookahead_samples),
    )
    command.extend(
        [
            "--lookahead_directions",
            str(profile.lookahead_directions),
            "--lookahead_samples",
            str(profile.lookahead_samples),
        ]
    )
    return command


def build_jobs(
    *,
    output_root: Path,
    level: str = DATA_LEVEL,
    python: str = sys.executable,
    episodes: int | None = None,
    eval_interval: int = EVAL_INTERVAL,
    device: str = "cpu",
    profile_ids=None,
) -> list[Job]:
    output_root = Path(output_root).resolve()
    if level not in DATA_LEVELS:
        raise ValueError(f"unsupported data level: {level!r}")
    if episodes is not None and int(episodes) <= 0:
        raise ValueError("episodes must be positive")
    if int(eval_interval) <= 0:
        raise ValueError("eval_interval must be positive")
    selected = (
        list(training_profiles_for_level(level))
        if profile_ids is None
        else [
            get_profile(profile_id, level=level)
            for profile_id in profile_ids
        ]
    )
    reference_only = [
        profile.profile_id
        for profile in selected
        if not profile.training_required
    ]
    if reference_only:
        raise ValueError(
            "reference-only profile(s) reuse the official E2E result and "
            f"must not be launched: {reference_only}"
        )
    jobs = []
    for profile in selected:
        job_episodes = (
            int(profile.training_episodes)
            if episodes is None
            else int(episodes)
        )
        if job_episodes <= 0:
            raise ValueError("profile has no positive episode budget")
        experiment_output = output_root / profile.profile_id
        launch_output = experiment_output / "drm_ho_lookahead_on"
        paths = build_output_paths(
            launch_output,
            level,
            "td3_bc",
            variant="paper_lookahead",
        )
        command = build_command(
            profile=profile,
            level=level,
            output_root=experiment_output,
            python=python,
            episodes=job_episodes,
            eval_interval=int(eval_interval),
            device=device,
        )
        jobs.append(
            Job(
                job_id=profile.profile_id,
                profile_id=profile.profile_id,
                sweep=profile.sweep,
                label=profile.label,
                role=profile.role,
                lookahead_directions=profile.lookahead_directions,
                lookahead_samples=profile.lookahead_samples,
                map_neighborhood_steps=profile.lookahead_samples,
                max_samples=profile.max_samples,
                lookahead_distance_m=profile.lookahead_distance_m,
                angular_spacing_deg=profile.angular_spacing_deg,
                level=level,
                episodes=job_episodes,
                eval_interval=int(eval_interval),
                seed=SEED,
                order=FROZEN_ORDERS_BY_LEVEL[level],
                output_root=experiment_output.resolve(),
                run_dir=paths["root"].resolve(),
                command=tuple(command),
            )
        )
    return jobs


def _map_hashes() -> dict[str, str]:
    map_directory = Path(PROTOCOL_ICC.map_directory)
    return {
        name: _sha256(map_directory / name)
        for name in ("RadioMap_G2A.npz", "RadioMap_A2G.npz")
    }


def build_manifest(jobs: list[Job], *, device: str) -> dict:
    level = jobs[0].level if jobs else DATA_LEVEL
    profiles = profiles_for_level(level)
    training_profiles = training_profiles_for_level(level)
    source_files = (
        "World.py",
        "Train_SINR.py",
        "evaluate_policy.py",
        "run_v15_icc_reward_curves.py",
        "run_jl_lookahead_scan.py",
        "jl_lookahead_scan_profiles.py",
        "simulation_protocol.py",
        "simulation_protocol_v16_config.py",
    )
    return {
        "schema": SCHEMA_VERSION,
        "seed": SEED,
        "data_level": level,
        "inspection_order": list(FROZEN_ORDERS_BY_LEVEL[level]),
        "payloads_mb": list(EXPECTED_PAYLOADS_BY_LEVEL[level]),
        "state_dim": 12,
        "action_dim": 2,
        "a2g_visible": True,
        "scan": {
            "J_values": list(J_VALUES),
            "L_values": list(L_VALUES),
            "fixed_L_for_J_sweep": DEFAULT_L,
            "fixed_J_for_L_sweep": DEFAULT_J,
            "unique_points": len(profiles),
            "new_training_points": len(training_profiles),
            "episodes_per_new_point": 100,
            "episodes_per_training_point": 100,
            "eval_interval": jobs[0].eval_interval if jobs else EVAL_INTERVAL,
        },
        "training_protocol": PROTOCOL_ICC.as_dict(),
        "default_reference": DEFAULT_REFERENCE_BY_LEVEL[level],
        "training_contract": {
            "from_scratch": True,
            "only_varying_fields": [
                "lookahead_directions",
                "lookahead_samples",
                "map_neighborhood_steps",
            ],
            "configuration": (
                "Current DRM-HO ICC-style canonical command: v16 ICC "
                "kinematics, 0.5 s slots, 2000-step horizon, 20 m segment "
                "acceptance, ICC adaptive exploration, positive net progress"
            ),
            "baseline_reference": (
                "J=8, L=5 reuses the official E2E Medium DRM-HO "
                "Lookahead-On formal result and is not retrained"
                if level == "medium"
                else
                "J=8, L=5 is trained inside the High scan because the "
                "official E2E High DRM-HO arm uses Lookahead-Off"
            ),
            "comparability_note": (
                "The 13 new Medium scan points share one 100-episode "
                "ICC-style configuration; J=8, L=5 is a separate formal "
                "E2E reference."
                if level == "medium"
                else
                "All 14 High scan points share the same 100-episode "
                "ICC-style configuration and form an equal-budget scan."
            ),
        },
        "profiles": [profile.as_dict() for profile in profiles],
        "jobs": [
            {
                **asdict(job),
                "output_root": str(job.output_root),
                "run_dir": str(job.run_dir),
                "command": list(job.command),
            }
            for job in jobs
        ],
        "code_files_sha256": {
            name: _sha256(ROOT / name) for name in source_files
        },
        "map_hashes": _map_hashes(),
        "device": device,
    }


def _read_json(path: Path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError, json.JSONDecodeError):
        return None


def expected_config_fields(job: Job) -> dict:
    return {
        "algorithm": "td3_bc",
        "variant": "paper_lookahead",
        "protocol_mode": "final",
        "protocol_version": PROTOCOL_ICC.version,
        "data_level": job.level,
        "episodes": job.episodes,
        "eval_interval": job.eval_interval,
        "seed": SEED,
        "total_steps": PROTOCOL_ICC.horizon_steps,
        "delta_t_s": PROTOCOL_ICC.delta_t_s,
        "acceptance_radius_m": PROTOCOL_ICC.acceptance_radius_m,
        "arrival_mode": PROTOCOL_ICC.arrival_mode,
        "payloads_mb": list(EXPECTED_PAYLOADS_BY_LEVEL[job.level]),
        "order": list(FROZEN_ORDERS_BY_LEVEL[job.level]),
        "state_dim": 12,
        "lookahead_enabled": True,
        "lookahead_directions": job.lookahead_directions,
        "lookahead_samples": job.lookahead_samples,
        "map_neighborhood_steps": job.map_neighborhood_steps,
        "exploration_strategy": "icc_adaptive",
        "progress_schema": "icc_positive_net_progress_m_v1",
        "a2g_blind": False,
        "a2g_potential_weight": 0.0,
        "a2g_upload_margin_weight": 0.0,
        "upload_rate_weight": 0.0,
        "preflight_success": True,
        "map_hashes": _map_hashes(),
    }


def inspect_existing_job(job: Job) -> dict:
    missing = [
        str(job.run_dir / name)
        for name in REQUIRED_COMPLETION_FILES
        if not (job.run_dir / name).is_file()
    ]
    actor_checkpoint = (
        job.run_dir / "models" / "td3_bc_td3_actoreval_best.pth"
    )
    if not actor_checkpoint.is_file():
        missing.append(str(actor_checkpoint))
    if missing:
        return {
            "status": "missing" if not job.run_dir.exists() else "incomplete",
            "missing": missing,
        }
    config = _read_json(job.run_dir / "run_config.json")
    history = _read_json(job.run_dir / "eval_history.json")
    if not isinstance(config, dict) or not isinstance(history, dict):
        return {"status": "invalid_json", "missing": []}
    expected = expected_config_fields(job)
    mismatched = {
        key: {"expected": value, "actual": config.get(key)}
        for key, value in expected.items()
        if config.get(key) != value
    }
    if mismatched:
        return {
            "status": "config_mismatch",
            "missing": [],
            "mismatched_fields": mismatched,
        }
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
                f"another J/L scan queue is running for {output_root} "
                f"(pid {pid})"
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


def _execute(job: Job) -> dict:
    job.run_dir.mkdir(parents=True, exist_ok=True)
    log_path = job.run_dir / "stdout.log"
    env = os.environ.copy()
    env.update(
        {
            "SIMULATION_PROTOCOL_VERSION": "v16",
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
    return {
        **asdict(job),
        "output_root": str(job.output_root),
        "run_dir": str(job.run_dir),
        "command": list(job.command),
        "returncode": int(result.returncode),
        "completed": (
            result.returncode == 0 and inspection["status"] == "complete"
        ),
        "completion_status": inspection["status"],
        "missing_artifacts": inspection["missing"],
        "elapsed_s": float(time.time() - started),
        "log": str(log_path),
    }


def _write_manifest(output_root: Path, manifest: dict) -> None:
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "matrix_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument(
        "--level",
        choices=DATA_LEVELS,
        default=DATA_LEVEL,
    )
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument(
        "--points",
        nargs="+",
        choices=[profile.profile_id for profile in ALL_PROFILES],
        default=None,
        help="subset of scan point IDs; J8_L5 is reference-only for Medium",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=None,
        help="diagnostic override; default is 100 for every new point",
    )
    parser.add_argument("--eval-interval", type=int, default=EVAL_INTERVAL)
    parser.add_argument("--parallel", type=int, default=1)
    parser.add_argument(
        "--device",
        choices=("cpu", "mps", "cuda"),
        default="cpu",
    )
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    if args.parallel <= 0:
        raise ValueError("parallel must be positive")
    output_root = (
        DEFAULT_OUTPUT_ROOT
        if args.output_root is None
        else args.output_root
    )
    if args.output_root is None and args.level != DATA_LEVEL:
        output_root = output_root.with_name(
            f"jl-lookahead-scan-icc-style-100ep-{args.level}-v1"
        )
    output_root = output_root.resolve()
    jobs = build_jobs(
        output_root=output_root,
        level=args.level,
        python=args.python,
        episodes=args.episodes,
        eval_interval=args.eval_interval,
        device=args.device,
        profile_ids=args.points,
    )
    manifest = build_manifest(jobs, device=args.device)
    _write_manifest(output_root, manifest)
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
            "incomplete or mismatched output directories require manual "
            f"cleanup or a new --output-root: {blocked}"
        )
    pending = [
        job for job in jobs if states[job.job_id]["status"] != "complete"
    ]
    if not pending:
        print(output_root / "matrix_manifest.json")
        return
    lock = _acquire_output_lock(output_root)
    try:
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=int(args.parallel)
        ) as pool:
            results = list(pool.map(_execute, pending))
    finally:
        _release_output_lock(lock)
    (output_root / "run_results.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    failed = [item for item in results if not item["completed"]]
    if failed:
        raise SystemExit(json.dumps(failed, indent=2))
    print(output_root / "run_results.json")


if __name__ == "__main__":
    main()
