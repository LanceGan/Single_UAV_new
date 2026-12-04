"""Run Mac-owned official final E5 jobs with a continuous worker pool."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from final_launch_profiles import (
    PROFILE_VERSION,
    get_profile,
    navigation_cli_args,
    profile_metadata,
    run_config_matches_profile,
    sinr_behavior_cli_args,
)
from run_final_e5 import (
    ORDER_CACHE_SCHEMA,
    acquire_output_lock,
    order_source_fingerprint,
    release_output_lock,
)
from simulation_protocol import PROTOCOL
from wu_dual_radio import WU_P3_ADAPTED_RSRP_THRESHOLD_DBM


ROOT = Path(__file__).resolve().parent
FORMAL_ROOT = (
    ROOT / "journal_results" / "e5-official-v6-map-aware"
)
OUTPUT_ROOT = FORMAL_ROOT / "mac"
ORDERS_PATH = FORMAL_ROOT / "orders.json"
LEVELS = ("low", "medium", "high")


@dataclass(frozen=True)
class Job:
    job_id: str
    group: str
    level: str
    order: tuple[int, ...] | None
    output_root: Path
    actual_run_dir: Path
    command: tuple[str, ...]
    launch_profile: str | None = None


def _orders():
    payload = json.loads(ORDERS_PATH.read_text(encoding="utf-8"))
    if payload.get("protocol_version") != PROTOCOL.version:
        raise ValueError("cached order protocol does not match the active protocol")
    if payload.get("launch_profile_version") != PROFILE_VERSION:
        raise ValueError("cached order launch profile is stale")
    if payload.get("cache_schema") != ORDER_CACHE_SCHEMA:
        raise ValueError("cached order schema is stale; regenerate orders.json")
    if payload.get("source_fingerprint") != order_source_fingerprint():
        raise ValueError("cached order fingerprint is stale; regenerate orders.json")
    return payload["orders"]


def _common(python: str, level: str, order, output_root: Path):
    return [
        python,
        str(ROOT / "Train_SINR.py"),
        "--protocol_mode",
        "final",
        "--data_level",
        level,
        "--episodes",
        str(PROTOCOL.training_episodes),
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
        str(output_root),
        "--device",
        "cpu",
    ]


def _actual_run_dir(output_root: Path, level: str, algorithm: str):
    return output_root / "baseline" / level / algorithm


def build_jobs(python: str = sys.executable) -> list[Job]:
    orders = _orders()
    jobs: list[Job] = []

    e5_groups = (
        ("communication_tsp_ca_td3", "ca_td3_repair"),
        ("eega_td3", "eega_td3_repair"),
    )
    for group, profile_name in e5_groups:
        profile = get_profile(profile_name)
        for level in LEVELS:
            output_root = OUTPUT_ROOT / group
            command = _common(
                python, level, orders[group][level]["order"], output_root
            )
            command += navigation_cli_args(profile)
            command += sinr_behavior_cli_args(profile)
            if profile.a2g_blind:
                command.append("--a2g_blind")
            jobs.append(
                Job(
                    job_id=f"E5/{group}/{level}",
                    group="E5",
                    level=level,
                    order=tuple(orders[group][level]["order"]),
                    output_root=output_root,
                    actual_run_dir=_actual_run_dir(
                        output_root, level, profile.algorithm
                    ),
                    command=tuple(command),
                    launch_profile=profile.name,
                )
            )

    for level in LEVELS:
        output_root = OUTPUT_ROOT / "wu_astar_pso"
        command = (
            python,
            str(ROOT / "run_wu_astar_pso.py"),
            "--level",
            level,
            "--objective",
            "energy",
            "--planning_rate_source",
            "none",
            "--constraint_mode",
            "p3_budget",
            "--p_threshold_dbm",
            str(WU_P3_ADAPTED_RSRP_THRESHOLD_DBM),
            "--output_root",
            str(output_root),
        )
        jobs.append(
            Job(
                job_id=f"E5/wu_astar_pso/{level}",
                group="E5",
                level=level,
                order=None,
                output_root=output_root,
                actual_run_dir=output_root / level,
                command=command,
            )
        )
    return jobs


def _command_value(command: tuple[str, ...], flag: str):
    try:
        index = command.index(flag)
    except ValueError:
        return None
    if index + 1 >= len(command):
        raise ValueError(f"{flag} has no value")
    return command[index + 1]


def _float_close(value, expected) -> bool:
    try:
        return np.isclose(float(value), float(expected), rtol=0.0, atol=1e-12)
    except (TypeError, ValueError):
        return False


@lru_cache(maxsize=1)
def _map_hashes() -> dict[str, str]:
    directory = Path(PROTOCOL.map_directory)
    return {
        name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
        for name in ("RadioMap_G2A.npz", "RadioMap_A2G.npz")
    }


def complete(job: Job) -> bool:
    run = job.actual_run_dir
    if not (
        (run / "run_config.json").is_file()
        and (run / "eval_history.json").is_file()
        and (run / "training_history.npz").is_file()
    ):
        return False
    try:
        config = json.loads((run / "run_config.json").read_text(encoding="utf-8"))
        eval_payload = json.loads((run / "eval_history.json").read_text(encoding="utf-8"))
        history = np.load(run / "training_history.npz", allow_pickle=False)
    except (OSError, ValueError, json.JSONDecodeError):
        return False

    if job.order is None:
        protocol = config.get("protocol") or {}
        return bool(
            config.get("protocol_mode") == "final"
            and config.get("protocol_version") == PROTOCOL.version
            and protocol.get("version") == PROTOCOL.version
            and config.get("algorithm") == "wu_astar_pso"
            and config.get("objective") == "energy"
            and config.get("planning_rate_source") == "none"
            and config.get("planning_a2g") is False
            and config.get("path_frozen_before_evaluation") is True
            and config.get("constraint_mode") == "p3_budget"
            and _float_close(
                (config.get("map_settings") or {}).get(
                    "p_threshold_dbm"
                ),
                WU_P3_ADAPTED_RSRP_THRESHOLD_DBM,
            )
            and (config.get("map_settings") or {}).get("association")
            == "dual_quality"
            and config.get("data_level") == job.level
            and sorted(config.get("order", [])) == list(range(1, 9))
            and config.get("payloads_mb")
            == PROTOCOL.payloads(job.level).tolist()
            and int(config.get("episodes", -1)) == 0
            and int(config.get("training_episodes", -1)) == 0
            and int(config.get("total_steps", -1)) == PROTOCOL.horizon_steps
            and int(config.get("seed", -1)) == PROTOCOL.training_seed
            and config.get("variant", "baseline") == "baseline"
            and config.get("qos_enforcement") == "continue"
            and config.get("qos_constraint") == "max_contiguous_outage"
            and config.get("map_hashes") == _map_hashes()
            and _float_close(config.get("dist_max"), PROTOCOL.world_speed_max)
            and _float_close(config.get("delta_t_s"), PROTOCOL.delta_t_s)
            and (run / "metrics.json").is_file()
            and eval_payload.get("eval_best")
            and eval_payload.get("history")
        )

    algorithm = _command_value(job.command, "--algorithm")
    expected_episodes = int(_command_value(job.command, "--episodes"))
    expected_total_steps = int(_command_value(job.command, "--total_steps"))
    expected_gamma = float(_command_value(job.command, "--gamma"))
    expected_outage = float(_command_value(job.command, "--outage_max_s"))
    expected_weights = (
        float(_command_value(job.command, "--objective_w1") or 0.5),
        float(_command_value(job.command, "--objective_w2") or 0.5),
    )
    expected_guide = (
        float(_command_value(job.command, "--guide_prob") or 0.0),
        float(_command_value(job.command, "--guide_min_prob") or 0.0),
    )
    expected_variant = _command_value(job.command, "--variant") or "baseline"
    expected_neighborhood_steps = int(
        _command_value(job.command, "--map_neighborhood_steps") or 1
    )
    protocol = config.get("protocol") or {}
    common_ok = (
        config.get("protocol_mode") == "final"
        and config.get("protocol_version") == PROTOCOL.version
        and protocol.get("version") == PROTOCOL.version
        and config.get("algorithm") == algorithm
        and config.get("data_level") == job.level
        and config.get("order") == list(job.order)
        and config.get("payloads_mb") == PROTOCOL.payloads(job.level).tolist()
        and int(config.get("episodes", -1)) == expected_episodes
        and int(config.get("total_steps", -1)) == expected_total_steps
        and int(config.get("seed", -1)) == PROTOCOL.training_seed
        and _float_close(config.get("gamma"), expected_gamma)
        and _float_close(config.get("outage_max_s"), expected_outage)
        and _float_close(config.get("objective_w1"), expected_weights[0])
        and _float_close(config.get("objective_w2"), expected_weights[1])
        and _float_close(config.get("guide_prob"), expected_guide[0])
        and _float_close(config.get("guide_min_prob"), expected_guide[1])
        and config.get("qos_enforcement") == "continue"
        and config.get("qos_constraint") == "max_contiguous_outage"
        and config.get("variant") == expected_variant
        and int(config.get("map_neighborhood_steps", 1))
        == expected_neighborhood_steps
        and config.get("device") == "cpu"
        and config.get("preflight_success") is True
        and config.get("allow_preflight_failure") is False
        and config.get("preflight_allowed_failure") is False
        and config.get("map_hashes") == _map_hashes()
        and _float_close(config.get("dist_max"), PROTOCOL.world_speed_max)
        and _float_close(config.get("delta_t_s"), PROTOCOL.delta_t_s)
        and _float_close(config.get("bandwidth_mhz"), PROTOCOL.bandwidth_mhz)
        and _float_close(protocol.get("delta_t_s"), PROTOCOL.delta_t_s)
        and int(protocol.get("horizon_steps", -1)) == PROTOCOL.horizon_steps
        and _float_close(protocol.get("speed_max_mps"), PROTOCOL.speed_max_mps)
        and _float_close(protocol.get("outage_budget_s"), PROTOCOL.outage_budget_s)
    )
    if not common_ok:
        return False
    if job.launch_profile is None:
        return False
    profile = get_profile(job.launch_profile)
    if not run_config_matches_profile(config, profile):
        return False
    best = eval_payload.get("eval_best") or eval_payload.get("best")
    if (
        not isinstance(best, dict)
        or not best
        or best.get("episode") is None
        or int(best["episode"]) <= 0
    ):
        return False
    if not (
        eval_payload.get("history")
        and "episode_rewards" in history.files
        and "episode_guided" in history.files
    ):
        return False
    return (
        np.asarray(history["episode_rewards"]).shape
        == (PROTOCOL.training_episodes,)
        and np.asarray(history["episode_guided"]).shape
        == (PROTOCOL.training_episodes,)
    )


def execute(job: Job) -> dict[str, object]:
    log_dir = OUTPUT_ROOT / "logs" / job.job_id.replace("/", "__")
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "stdout.log"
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
        "actual_run_dir": str(job.actual_run_dir),
        "returncode": int(result.returncode),
        "elapsed_s": float(time.time() - started),
        "completed": complete(job),
        "log": str(log_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=9)
    parser.add_argument("--plan_only", action="store_true")
    parser.add_argument("--job", action="append", help="run only matching job IDs")
    parser.add_argument(
        "--allow_partial_restart",
        action="store_true",
        help="Reuse incomplete Mac output directories after manual inspection.",
    )
    args = parser.parse_args()
    if args.workers <= 0:
        raise ValueError("workers must be positive")
    jobs = build_jobs()
    if args.job:
        selected = set(args.job)
        jobs = [job for job in jobs if job.job_id in selected]
        missing = selected - {job.job_id for job in jobs}
        if missing:
            raise ValueError(f"unknown job IDs: {sorted(missing)}")
    pending = [job for job in jobs if not complete(job)]
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    manifest = {
        "protocol_version": PROTOCOL.version,
        "launch_profile_version": PROFILE_VERSION,
        "order_cache_schema": ORDER_CACHE_SCHEMA,
        "order_source_fingerprint": order_source_fingerprint(),
        "source_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "machine": "mac",
        "workers": args.workers,
        "jobs": [
            {
                **asdict(job),
                "launch_profile_metadata": (
                    profile_metadata(job.launch_profile)
                    if job.launch_profile is not None
                    else None
                ),
                "command": list(job.command),
                "output_root": str(job.output_root),
                "actual_run_dir": str(job.actual_run_dir),
                "complete": complete(job),
            }
            for job in jobs
        ],
        "pending_count": len(pending),
    }
    (OUTPUT_ROOT / "mac_queue_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    if args.plan_only:
        print(json.dumps(manifest, indent=2, ensure_ascii=False))
        return
    if not args.allow_partial_restart:
        partial = [
            str(job.actual_run_dir)
            for job in pending
            if job.actual_run_dir.exists()
            and any(job.actual_run_dir.iterdir())
        ]
        if partial:
            raise RuntimeError(
                "incomplete Mac run directories already exist; archive or "
                f"inspect them first: {partial}"
            )

    results = []
    lock = acquire_output_lock(OUTPUT_ROOT)
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            future_jobs = {pool.submit(execute, job): job for job in pending}
            for future in concurrent.futures.as_completed(future_jobs):
                result = future.result()
                results.append(result)
                print(
                    json.dumps(
                        {
                            "job_id": result["job_id"],
                            "returncode": result["returncode"],
                            "completed": result["completed"],
                            "elapsed_s": result["elapsed_s"],
                        },
                        ensure_ascii=False,
                    ),
                    flush=True,
                )
                (OUTPUT_ROOT / "mac_run_results.json").write_text(
                    json.dumps(results, indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )
    finally:
        release_output_lock(lock)
    failed = [item for item in results if not item["completed"]]
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
