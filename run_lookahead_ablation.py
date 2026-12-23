#!/usr/bin/env python3
"""Plan and run the matched lookahead ablation/sensitivity training jobs."""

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

from benchmark_lookahead_runtime import (
    benchmark_all,
    write_runtime_outputs,
)
from final_launch_profiles_v15 import (
    DRM_HO_V15_PROFILE,
    navigation_cli_args,
    profile_metadata,
    reward_cli_args,
    sinr_behavior_cli_args,
)
from lookahead_ablation_profiles import (
    DATA_LEVELS,
    EVAL_INTERVAL,
    EXPECTED_PAYLOADS_MB,
    FROZEN_PRIGA_ORDERS,
    LOOKAHEAD_PROFILES,
    SCHEMA_VERSION,
    SEED,
    TRAINING_PROFILES,
    LookaheadAblationProfile,
    get_lookahead_profile,
    run_config_matches_profile,
)
from simulation_protocol_v15 import PROTOCOL_V15
from training_config import build_output_paths


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT_ROOT = (
    ROOT
    / "journal_results"
    / "lookahead-ablation-sensitivity-v15-v1"
)
REQUIRED_COMPLETION_FILES = (
    "run_config.json",
    "eval_history.json",
    "training_history.npz",
)


@dataclass(frozen=True)
class Job:
    job_id: str
    experiment_id: str
    slug: str
    label: str
    role: str
    lookahead_enabled: bool
    lookahead_directions: int | None
    lookahead_samples: int | None
    map_neighborhood_steps: int
    max_samples: int | None
    lookahead_distance_m: float | None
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
    profile: LookaheadAblationProfile,
    level: str,
    output_root: Path,
    python: str,
    episodes: int,
    eval_interval: int,
    device: str,
) -> list[str]:
    launch_args = [
        *sinr_behavior_cli_args(DRM_HO_V15_PROFILE),
        *navigation_cli_args(DRM_HO_V15_PROFILE),
        *reward_cli_args(DRM_HO_V15_PROFILE),
    ]
    launch_args = _replace_option(
        launch_args,
        "--map_neighborhood_steps",
        str(profile.map_neighborhood_steps),
    )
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
        str(PROTOCOL_V15.horizon_steps),
        "--outage_max_s",
        str(PROTOCOL_V15.outage_budget_s),
        "--qos_enforcement",
        "continue",
        "--seed",
        str(SEED),
        "--eval_interval",
        str(eval_interval),
        "--gamma",
        str(PROTOCOL_V15.gamma),
        "--order",
        ",".join(str(node) for node in FROZEN_PRIGA_ORDERS[level]),
        "--output_root",
        str(output_root),
        *launch_args,
        "--device",
        device,
    ]
    if profile.lookahead_enabled:
        command.extend(
            [
                "--lookahead_enabled",
                "--lookahead_directions",
                str(profile.lookahead_directions),
                "--lookahead_samples",
                str(profile.lookahead_samples),
            ]
        )
    else:
        command.append("--disable_lookahead")
    return command


def build_jobs(
    *,
    output_root: Path,
    python: str = sys.executable,
    episodes: int | None = None,
    eval_interval: int = EVAL_INTERVAL,
    device: str = "cpu",
    experiment_ids=None,
) -> list[Job]:
    output_root = Path(output_root).resolve()
    if episodes is not None and int(episodes) <= 0:
        raise ValueError("episodes must be positive")
    if int(eval_interval) <= 0:
        raise ValueError("eval_interval must be positive")
    selected = (
        list(TRAINING_PROFILES)
        if experiment_ids is None
        else [
            get_lookahead_profile(experiment_id)
            for experiment_id in experiment_ids
        ]
    )
    reference_only = [
        profile.experiment_id
        for profile in selected
        if not profile.training_required
    ]
    if reference_only:
        raise ValueError(
            "reference-only experiment(s) must reuse the official DRM-HO "
            f"results and are not training jobs: {reference_only}"
        )
    jobs = []
    for profile in selected:
        job_episodes = (
            profile.training_episodes
            if episodes is None
            else int(episodes)
        )
        if job_episodes is None or int(job_episodes) <= 0:
            raise ValueError(
                f"{profile.experiment_id} has no positive training episode "
                "budget"
            )
        experiment_output = output_root / profile.experiment_id
        for level in profile.data_levels:
            paths = build_output_paths(
                experiment_output,
                level,
                DRM_HO_V15_PROFILE.algorithm,
                variant=DRM_HO_V15_PROFILE.variant,
            )
            command = build_command(
                profile=profile,
                level=level,
                output_root=experiment_output,
                python=python,
                episodes=int(job_episodes),
                eval_interval=int(eval_interval),
                device=device,
            )
            jobs.append(
                Job(
                    job_id=f"{profile.experiment_id}-{level}",
                    experiment_id=profile.experiment_id,
                    slug=f"{profile.slug}-{level}",
                    label=profile.label,
                    role=profile.role,
                    lookahead_enabled=profile.lookahead_enabled,
                    lookahead_directions=profile.lookahead_directions,
                    lookahead_samples=profile.lookahead_samples,
                    map_neighborhood_steps=profile.map_neighborhood_steps,
                    max_samples=profile.max_samples,
                    lookahead_distance_m=profile.lookahead_distance_m,
                    level=level,
                    episodes=int(job_episodes),
                    eval_interval=int(eval_interval),
                    seed=SEED,
                    order=FROZEN_PRIGA_ORDERS[level],
                    output_root=experiment_output.resolve(),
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
        "lookahead_ablation_profiles.py",
        "run_lookahead_ablation.py",
        "benchmark_lookahead_runtime.py",
        "simulation_protocol_v15.py",
        "simulation_protocol_v15_config.py",
    )
    map_directory = Path(PROTOCOL_V15.map_directory)
    manifest_levels = DATA_LEVELS
    reference_profiles = [
        profile
        for profile in LOOKAHEAD_PROFILES
        if not profile.training_required
    ]
    episodes_by_configuration = {
        experiment_id: next(
            job.episodes
            for job in jobs
            if job.experiment_id == experiment_id
        )
        for experiment_id in dict.fromkeys(
            job.experiment_id for job in jobs
        )
    }
    return {
        "schema": SCHEMA_VERSION,
        "protocol_version": PROTOCOL_V15.version,
        "protocol": PROTOCOL_V15.as_dict(),
        "seed": SEED,
        "ablation_data_levels": list(DATA_LEVELS),
        "parameter_sweep_data_level": "medium",
        "payloads_mb_by_level": {
            level: list(EXPECTED_PAYLOADS_MB[level])
            for level in manifest_levels
        },
        "inspection_orders_by_level": {
            level: list(FROZEN_PRIGA_ORDERS[level])
            for level in manifest_levels
        },
        "inspection_order_provenance": (
            "Frozen v15 PRIGA output for each corresponding data level. "
            "E1 uses the level-specific order; Medium-only sweeps use the "
            "Medium order."
        ),
        "state_dim": 12,
        "action_dim": 2,
        "a2g_visible": True,
        "base_profile": profile_metadata(DRM_HO_V15_PROFILE),
        "reference_profiles": [
            {
                **profile.as_dict(),
                "reference_source": profile.reference_source,
            }
            for profile in reference_profiles
        ],
        "episodes_by_configuration": episodes_by_configuration,
        "episodes_by_job": {
            job.job_id: job.episodes for job in jobs
        },
        "reference_episodes": {
            profile.experiment_id: profile.training_episodes
            for profile in reference_profiles
        },
        "eval_interval": jobs[0].eval_interval if jobs else EVAL_INTERVAL,
        "device": device,
        "model_selection": (
            "eval_best: deterministic guide-free evaluation, feasible first, "
            "then minimum T + tau"
        ),
        "training_contract": {
            "from_scratch": True,
            "same_reward_configuration": True,
            "same_navigation_configuration": True,
            "only_varying_fields": [
                "lookahead_enabled",
                "lookahead_directions",
                "lookahead_samples",
            ],
            "training_instances": len(jobs),
            "training_configuration_count": len(
                {job.experiment_id for job in jobs}
            ),
            "episode_budget_policy": (
                "E1 uses formal 3000 episodes at each data level; "
                "E2/E4-E9 use 100-episode Medium-only sensitivity runs; "
                "E3 reuses official e2e DRM-HO formal results"
            ),
            "lookahead_off_observation": (
                "12D state retained; four trailing direction features are "
                "zero and no lookahead map queries are issued"
            ),
            "runtime_metrics_policy": (
                "Measure all configurations on identical fixed positions in "
                "one process; cumulative environment steps and gradient "
                "updates are intentionally not required for this figure set"
            ),
        },
        "code_files_sha256": {
            name: _sha256(ROOT / name) for name in source_files
        },
        "map_hashes": {
            name: _sha256(map_directory / name)
            for name in ("RadioMap_G2A.npz", "RadioMap_A2G.npz")
        },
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


def _protocol_map_hashes() -> dict[str, str]:
    map_directory = Path(PROTOCOL_V15.map_directory)
    return {
        name: _sha256(map_directory / name)
        for name in ("RadioMap_G2A.npz", "RadioMap_A2G.npz")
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
    actor_checkpoint = (
        job.run_dir
        / "models"
        / "td3_bc_td3_actoreval_best.pth"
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
    profile = get_lookahead_profile(job.experiment_id)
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
        and config.get("map_hashes") == _protocol_map_hashes()
        and config.get("preflight_success") is True
        and run_config_matches_profile(config, profile)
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
                f"another lookahead queue is running for {output_root} "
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


def _write_manifest(output_root: Path, manifest: dict) -> None:
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "matrix_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument(
        "--experiments",
        nargs="+",
        choices=[profile.experiment_id for profile in LOOKAHEAD_PROFILES],
        default=None,
        help="subset of configurations; E1 expands to Low/Medium/High and "
             "Medium-only J/L sweeps are added by default. E3 is reference-only.",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=None,
        help="optional episode override for smoke runs; by default E1 uses "
             "3000 and E2/E4-E9 use 100 episodes",
    )
    parser.add_argument("--eval-interval", type=int, default=EVAL_INTERVAL)
    parser.add_argument("--parallel", type=int, default=1)
    parser.add_argument(
        "--device",
        choices=("cpu", "mps", "cuda"),
        default="cpu",
    )
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument(
        "--skip-runtime-benchmark",
        action="store_true",
        help="skip the shared fixed-position lookahead runtime benchmark",
    )
    parser.add_argument(
        "--runtime-only",
        action="store_true",
        help="run only the shared runtime benchmark and exit",
    )
    parser.add_argument(
        "--runtime-samples",
        type=int,
        default=500,
    )
    parser.add_argument("--runtime-warmup", type=int, default=20)
    args = parser.parse_args()
    if args.parallel <= 0:
        raise ValueError("parallel must be positive")
    if args.runtime_samples <= 0:
        raise ValueError("runtime samples must be positive")
    if args.runtime_warmup < 0:
        raise ValueError("runtime warmup must be non-negative")
    output_root = args.output_root.resolve()
    requested_experiments = (
        None if args.experiments is None else tuple(args.experiments)
    )
    reference_only_ids = {
        profile.experiment_id
        for profile in LOOKAHEAD_PROFILES
        if not profile.training_required
    }
    if requested_experiments is None:
        training_experiment_ids = None
        runtime_experiment_ids = tuple(
            profile.experiment_id for profile in LOOKAHEAD_PROFILES
        )
    elif args.runtime_only:
        training_experiment_ids = tuple(
            experiment_id
            for experiment_id in requested_experiments
            if experiment_id not in reference_only_ids
        )
        runtime_experiment_ids = requested_experiments
    else:
        selected_reference_only = sorted(
            set(requested_experiments) & reference_only_ids
        )
        if selected_reference_only:
            raise ValueError(
                "E3 is reference-only and must reuse the official v15 "
                "DRM-HO results; do not launch it as a training job"
            )
        training_experiment_ids = requested_experiments
        runtime_experiment_ids = requested_experiments
    jobs = build_jobs(
        output_root=output_root,
        python=args.python,
        episodes=args.episodes,
        eval_interval=args.eval_interval,
        device=args.device,
        experiment_ids=training_experiment_ids,
    )
    manifest = build_manifest(jobs, device=args.device)
    _write_manifest(output_root, manifest)

    if not args.skip_runtime_benchmark:
        runtime_payload = benchmark_all(
            sample_count=args.runtime_samples,
            warmup=args.runtime_warmup,
            profiles=[
                get_lookahead_profile(experiment_id)
                for experiment_id in runtime_experiment_ids
            ],
        )
        write_runtime_outputs(runtime_payload, output_root)
    if args.plan_only or args.runtime_only:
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
        json.dumps(results, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    failed = [item for item in results if not item["completed"]]
    if failed:
        raise SystemExit(json.dumps(failed, indent=2))
    print(output_root / "run_results.json")


if __name__ == "__main__":
    main()
