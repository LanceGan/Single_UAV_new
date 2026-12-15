#!/usr/bin/env python3
"""Run matched DRM-HO A2G-aware and A2G-blind ablation jobs."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import final_launch_profiles as launch_profiles
from run_final_e5 import acquire_output_lock, release_output_lock
from simulation_protocol import PROTOCOL


ROOT = Path(__file__).resolve().parent
LEVELS = ("low", "medium", "high")
ORDERS_PATH = (
    ROOT
    / "journal_results"
    / "e5-official-v12-b2-medium700-1000ep-v1"
    / "orders.json"
)
DEFAULT_OUTPUT = (
    ROOT
    / "journal_results"
    / "e5-v25-drm-a2g-blind-ablation-1000ep-v1"
)


@dataclass(frozen=True)
class Job:
    level: str
    output_root: Path
    run_dir: Path
    command: tuple[str, ...]


def _load_orders() -> dict:
    payload = json.loads(ORDERS_PATH.read_text(encoding="utf-8"))
    if payload.get("protocol_version") != PROTOCOL.version:
        raise ValueError("cached PRIGA orders do not match the frozen protocol")
    return payload["orders"]["drm_ho"]


def build_jobs(
    *,
    output_root: Path,
    python: str,
    levels=LEVELS,
    episodes: int,
    device: str,
    a2g_blind: bool = True,
) -> list[Job]:
    orders = _load_orders()
    profile = (
        launch_profiles.DRM_HO_A2G_BLIND_ABLATION_PROFILE
        if a2g_blind
        else launch_profiles.DRM_HO_PROFILE
    )
    run_label = "drm_ho_a2g_blind" if a2g_blind else "drm_ho_a2g_aware"
    jobs = []
    for level in levels:
        run_root = output_root / run_label
        run = run_root / "baseline" / level / "td3_bc"
        order = [int(node) for node in orders[level]["order"]]
        command = [
            python,
            str(ROOT / "Train_SINR.py"),
            "--protocol_mode",
            "final",
            "--data_level",
            level,
            "--episodes",
            str(episodes),
            "--total_steps",
            str(PROTOCOL.horizon_steps),
            "--outage_max_s",
            str(PROTOCOL.outage_budget_s),
            "--qos_enforcement",
            "continue",
            "--seed",
            str(PROTOCOL.training_seed),
            "--eval_interval",
            "25",
            "--gamma",
            str(PROTOCOL.gamma),
            "--order",
            ",".join(str(node) for node in order),
            "--output_root",
            str(run_root),
            *launch_profiles.sinr_behavior_cli_args(profile),
            *launch_profiles.navigation_cli_args(profile),
            *launch_profiles.reward_cli_args(profile),
            "--boundary_heading_projection",
            "--boundary_guard_margin_m",
            "0.0",
            "--progress_speed_weight",
            "1.0",
            "--device",
            device,
        ]
        if a2g_blind:
            command.insert(-2, "--a2g_blind")
        jobs.append(Job(level, run_root, run, tuple(command)))
    return jobs


def _execute(job: Job) -> dict:
    job.run_dir.mkdir(parents=True, exist_ok=True)
    log_path = job.run_dir / "stdout.log"
    env = os.environ.copy()
    env.update(
        {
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
    return {
        **asdict(job),
        "output_root": str(job.output_root),
        "run_dir": str(job.run_dir),
        "command": list(job.command),
        "returncode": int(result.returncode),
        "completed": result.returncode == 0,
        "elapsed_s": float(time.time() - started),
        "log": str(log_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--levels", nargs="+", choices=LEVELS, default=LEVELS)
    parser.add_argument("--episodes", type=int, default=PROTOCOL.training_episodes)
    parser.add_argument("--parallel", type=int, default=3)
    parser.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
    parser.add_argument(
        "--a2g-aware",
        action="store_true",
        help="Run the matched A2G-aware control instead of the default blind arm.",
    )
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    output_root = args.output_root.resolve()
    a2g_blind = not bool(args.a2g_aware)
    jobs = build_jobs(
        output_root=output_root,
        python=args.python,
        levels=tuple(args.levels),
        episodes=args.episodes,
        device=args.device,
        a2g_blind=a2g_blind,
    )
    output_root.mkdir(parents=True, exist_ok=True)
    profile = (
        launch_profiles.DRM_HO_A2G_BLIND_ABLATION_PROFILE
        if a2g_blind
        else launch_profiles.DRM_HO_PROFILE
    )
    manifest = {
        "schema": "drm-a2g-ablation-v1",
        "protocol_version": PROTOCOL.version,
        "arm": "blind" if a2g_blind else "aware",
        "episodes": args.episodes,
        "device": args.device,
        "profile": launch_profiles.profile_metadata(profile),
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
    (output_root / "matrix_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    if args.plan_only:
        print(json.dumps(manifest, indent=2, ensure_ascii=False))
        return
    lock = acquire_output_lock(output_root)
    try:
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=max(1, int(args.parallel))
        ) as pool:
            results = list(pool.map(_execute, jobs))
    finally:
        release_output_lock(lock)
    (output_root / "run_results.json").write_text(
        json.dumps(results, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    failed = [item for item in results if item["returncode"] != 0]
    if failed:
        raise SystemExit(json.dumps(failed, indent=2))
    print(output_root / "run_results.json")


if __name__ == "__main__":
    main()
