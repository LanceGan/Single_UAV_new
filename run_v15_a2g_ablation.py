#!/usr/bin/env python3
"""Run the V15 A2G-blind half-step 3000-episode ablation."""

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

import final_launch_profiles as launch_profiles_v14
from evaluate_policy import PAPER_LOOKAHEAD_A2G_BLIND_STATE_SCHEMA
from final_launch_profiles_v15 import (
    DRM_HO_V15_A2G_BLIND_PROFILE,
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
from simulation_protocol_v15 import PROTOCOL_V15
from simulation_protocol_v17 import PROTOCOL_V17
from training_config import build_output_paths


ROOT = Path(__file__).resolve().parent
SCHEMA_VERSION = "drm-a2g-ablation-v15-halfstep-3000-v1"
DEFAULT_EPISODES = int(PROTOCOL_V15.training_episodes)
DEFAULT_EVAL_INTERVAL = 25
SEED = int(PROTOCOL_V15.training_seed)
DEFAULT_OUTPUT_ROOT = (
    ROOT
    / "journal_results"
    / "e5-official-v15-a2g-blind-halfstep-3000ep-v1"
)
RUN_LABEL = "drm_ho_v15_a2g_blind"
REQUIRED_COMPLETION_FILES = (
    "run_config.json",
    "eval_history.json",
    "training_history.npz",
)


@dataclass(frozen=True)
class Job:
    job_id: str
    level: str
    episodes: int
    eval_interval: int
    seed: int
    order: tuple[int, ...]
    output_root: Path
    run_dir: Path
    command: tuple[str, ...]


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _map_hashes() -> dict[str, str]:
    directory = Path(PROTOCOL_V15.map_directory)
    return {
        name: _sha256(directory / name)
        for name in ("RadioMap_G2A.npz", "RadioMap_A2G.npz")
    }


def _build_command(
    *,
    level: str,
    output_root: Path,
    python: str,
    episodes: int,
    eval_interval: int,
    device: str,
) -> list[str]:
    profile = DRM_HO_V15_A2G_BLIND_PROFILE
    return [
        python,
        str(ROOT / "Train_SINR.py"),
        "--protocol_mode",
        "final",
        "--data_level",
        level,
        "--episodes",
        str(int(episodes)),
        "--total_steps",
        str(PROTOCOL_V17.horizon_steps),
        "--outage_max_s",
        str(PROTOCOL_V15.outage_budget_s),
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
        "--a2g_blind",
        "--save_eval_checkpoints",
        "--device",
        device,
    ]


def build_jobs(
    *,
    output_root: Path,
    python: str = sys.executable,
    levels=DATA_LEVELS,
    episodes: int = DEFAULT_EPISODES,
    eval_interval: int = DEFAULT_EVAL_INTERVAL,
    device: str = "cpu",
) -> list[Job]:
    output_root = Path(output_root).resolve()
    if int(episodes) <= 0 or int(eval_interval) <= 0:
        raise ValueError("episodes and eval_interval must be positive")
    run_base = output_root / RUN_LABEL
    jobs = []
    for level in levels:
        paths = build_output_paths(
            run_base,
            level,
            DRM_HO_V15_PROFILE.algorithm,
            variant=DRM_HO_V15_PROFILE.variant,
        )
        command = _build_command(
            level=level,
            output_root=run_base,
            python=python,
            episodes=int(episodes),
            eval_interval=int(eval_interval),
            device=device,
        )
        jobs.append(
            Job(
                job_id=f"a2g_blind/{level}",
                level=level,
                episodes=int(episodes),
                eval_interval=int(eval_interval),
                seed=SEED,
                order=FROZEN_PRIGA_ORDERS[level],
                output_root=run_base.resolve(),
                run_dir=paths["root"].resolve(),
                command=tuple(command),
            )
        )
    return jobs


def build_manifest(jobs: list[Job], *, device: str) -> dict:
    source_files = (
        "World.py",
        "Train_SINR.py",
        "evaluate_policy.py",
        "final_launch_profiles_v15.py",
        "evaluate_v15_a2g_blind_formal.py",
        "run_v15_a2g_ablation.py",
        "simulation_protocol_v15.py",
        "simulation_protocol_v15_config.py",
        "simulation_protocol_v17.py",
        "simulation_protocol_v17_config.py",
    )
    return {
        "schema": SCHEMA_VERSION,
        "protocol_version": PROTOCOL_V17.version,
        "protocol": PROTOCOL_V17.as_dict(),
        "training_protocol_version": PROTOCOL_V17.version,
        "training_protocol": PROTOCOL_V17.as_dict(),
        "evaluation_protocol_version": PROTOCOL_V15.version,
        "evaluation_protocol": PROTOCOL_V15.as_dict(),
        "seed": SEED,
        "episodes": jobs[0].episodes if jobs else DEFAULT_EPISODES,
        "eval_interval": (
            jobs[0].eval_interval if jobs else DEFAULT_EVAL_INTERVAL
        ),
        "levels": [job.level for job in jobs],
        "payloads_mb_by_level": {
            level: list(EXPECTED_PAYLOADS_MB[level])
            for level in DATA_LEVELS
        },
        "inspection_orders_by_level": {
            level: list(FROZEN_PRIGA_ORDERS[level])
            for level in DATA_LEVELS
        },
        "blind_profile": profile_metadata(DRM_HO_V15_A2G_BLIND_PROFILE),
        "visible_reference": {
            "profile": profile_metadata(DRM_HO_V15_PROFILE),
            "source": (
                "Official v15 end-to-end DRM-HO results at the matching "
                "data level; not retrained in this A2G-blind ablation"
            ),
        },
        "controlled_removals": [
            "current A2G SNR observation replaced by a zero placeholder",
            "A2G lookahead direction replaced by zero placeholders",
            "A2G batch radio-map query skipped during lookahead",
            "A2G potential reward disabled",
            "A2G upload-margin reward disabled",
            "A2G upload-rate reward disabled",
            "World A2G-aware upload-leg bonus disabled",
        ],
        "retained": [
            "current G2A outage-probability observation",
            "G2A lookahead direction over J=8 and L=5",
            "shared progress, G2A outage-risk, contiguous-outage and "
            "upload-delay rewards",
            "v15 navigation, exploration, terminal and optimizer settings",
        ],
        "budget_note": (
            "A2G-blind trains for 3000 episodes under the V15 formal profile "
            "with only the training discretization changed to 0.5 s / 2000 "
            "steps. The final eval_best actor is re-ranked under the original "
            "V15 formal 0.1 s / 10000-step deterministic evaluation protocol."
        ),
        "device": device,
        "code_files_sha256": {
            name: _sha256(ROOT / name) for name in source_files
        },
        "map_hashes": _map_hashes(),
        "jobs": [
            {
                **asdict(job),
                "output_root": str(job.output_root),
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


def inspect_existing_job(job: Job) -> dict:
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
    expected_profile = DRM_HO_V15_A2G_BLIND_PROFILE
    config_ok = (
        config.get("protocol_version") == PROTOCOL_V17.version
        and config.get("protocol_mode") == "final"
        and config.get("data_level") == job.level
        and config.get("payloads_mb")
        == PROTOCOL_V15.payloads(job.level).tolist()
        and config.get("order") == list(job.order)
        and int(config.get("episodes", -1)) == job.episodes
        and int(config.get("eval_interval", -1)) == job.eval_interval
        and int(config.get("seed", -1)) == SEED
        and int(config.get("total_steps", -1)) == PROTOCOL_V17.horizon_steps
        and abs(float(config.get("delta_t_s", -1.0)) - PROTOCOL_V17.delta_t_s)
        < 1e-12
        and int(config.get("state_dim", -1)) == 12
        and config.get("a2g_blind") is True
        and config.get("state_schema")
        == PAPER_LOOKAHEAD_A2G_BLIND_STATE_SCHEMA
        and config.get("map_hashes") == _map_hashes()
        and config.get("preflight_success") is True
        and launch_profiles_v14.run_config_matches_profile(
            config,
            expected_profile,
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
                f"another A2G ablation queue is running for {output_root} "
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
            "SIMULATION_PROTOCOL_VERSION": "v17",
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
            result.returncode == 0
            and inspection["status"] == "complete"
        ),
        "completion_status": inspection["status"],
        "missing_artifacts": inspection["missing"],
        "elapsed_s": float(time.time() - started),
        "log": str(log_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument(
        "--levels",
        nargs="+",
        choices=DATA_LEVELS,
        default=list(DATA_LEVELS),
    )
    parser.add_argument("--episodes", type=int, default=DEFAULT_EPISODES)
    parser.add_argument(
        "--eval-interval",
        type=int,
        default=DEFAULT_EVAL_INTERVAL,
    )
    parser.add_argument("--parallel", type=int, default=3)
    parser.add_argument(
        "--device",
        choices=("cpu", "mps", "cuda"),
        default="cpu",
    )
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    if args.parallel <= 0:
        raise ValueError("parallel must be positive")
    output_root = args.output_root.resolve()
    jobs = build_jobs(
        output_root=output_root,
        python=args.python,
        levels=tuple(args.levels),
        episodes=args.episodes,
        eval_interval=args.eval_interval,
        device=args.device,
    )
    manifest = build_manifest(jobs, device=args.device)
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "matrix_manifest.json").write_text(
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
            "incomplete or mismatched A2G ablation outputs require manual "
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
        json.dumps(results, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    failed = [item for item in results if not item["completed"]]
    if failed:
        raise SystemExit(json.dumps(failed, indent=2))
    print(output_root / "run_results.json")


if __name__ == "__main__":
    main()
