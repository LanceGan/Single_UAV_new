"""Run the official final E1, E3, and E4A component experiments.

The runner keeps independent output trees per machine, refuses to reuse
partial directories, and validates every completed run against the job command
and frozen protocol before skipping it.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import os
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, replace
from functools import lru_cache
from pathlib import Path

import numpy as np

import final_launch_profiles as launch_profiles
from run_final_e5 import (
    ORDER_CACHE_SCHEMA,
    acquire_output_lock,
    order_source_fingerprint,
    release_output_lock,
)
from simulation_protocol import PROTOCOL


ROOT = Path(__file__).resolve().parent
ORDERS_PATH = (
    ROOT / "journal_results" / "e5-official-v12-common-guidance" / "orders.json"
)
LEVELS = ("low", "medium", "high")
QOS_BUDGETS = (3.0, 4.0, 6.0, 8.0)


@dataclass(frozen=True)
class Job:
    job_id: str
    group: str
    level: str
    trainer: str
    order: tuple[int, ...]
    output_root: Path
    actual_run_dir: Path
    command: tuple[str, ...]
    a2g_blind: bool = False
    launch_profile: str | None = None


def _job_profile(job: Job) -> launch_profiles.LaunchProfile | None:
    if job.trainer == "ca_td3":
        return _ca_profile(blind=job.a2g_blind)
    if job.launch_profile is None:
        return None
    return launch_profiles.get_profile(job.launch_profile)


def load_orders() -> dict:
    payload = json.loads(ORDERS_PATH.read_text(encoding="utf-8"))
    if payload.get("protocol_version") != PROTOCOL.version:
        raise ValueError("cached order protocol is stale")
    if payload.get("launch_profile_version") != launch_profiles.PROFILE_VERSION:
        raise ValueError("cached order launch profile is stale")
    if payload.get("cache_schema") != ORDER_CACHE_SCHEMA:
        raise ValueError("cached order schema is stale")
    if payload.get("source_fingerprint") != order_source_fingerprint():
        raise ValueError("cached order source fingerprint is stale")
    return payload["orders"]


def _common_sinr(
    python: str,
    level: str,
    order: tuple[int, ...],
    output_root: Path,
    device: str,
    qos_budget: float,
) -> list[str]:
    command = [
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
        str(qos_budget),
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
        device,
    ]
    if not np.isclose(qos_budget, PROTOCOL.outage_budget_s):
        command.append("--allow_qos_budget_override")
    return command


def _ca_profile(*, blind: bool):
    if not blind:
        return launch_profiles.CA_TD3_PROFILE
    return replace(
        launch_profiles.CA_TD3_PROFILE,
        name="ca_td3_blind",
        a2g_blind=True,
        state_dim=7,
        variant="baseline",
        map_neighborhood_steps=1,
        a2g_potential_weight=0.0,
        upload_rate_weight=0.0,
    )


def _ca_flags(*, blind: bool = False) -> list[str]:
    profile = _ca_profile(blind=blind)
    command = [
        *launch_profiles.sinr_behavior_cli_args(profile),
        *launch_profiles.navigation_cli_args(profile),
    ]
    if blind:
        command.append("--a2g_blind")
    return command


def _e3_ca_profile(*, blind: bool):
    profile = launch_profiles.CA_TD3_REPAIR_PROFILE
    if not blind:
        return profile
    return replace(
        profile,
        name="ca_td3_blind",
        a2g_blind=True,
        state_dim=7,
        a2g_potential_weight=0.0,
        upload_delay_weight=0.0,
        upload_rate_weight=0.0,
    )


def _e1_ca_job(
    python: str, base: Path, level: str, order: tuple[int, ...], device: str
) -> Job:
    output_root = base / "E1" / "ca_td3"
    command = _common_sinr(
        python, level, order, output_root, device, PROTOCOL.outage_budget_s
    )
    command += _ca_flags()
    return Job(
        job_id=f"E1/ca_td3/{level}",
        group="E1",
        level=level,
        trainer="ca_td3",
        order=order,
        output_root=output_root,
        actual_run_dir=(
            output_root
            / launch_profiles.CA_TD3_PROFILE.variant
            / level
            / "td3_bc"
        ),
        command=tuple(command),
        launch_profile=launch_profiles.CA_TD3_PROFILE.name,
    )


def _e1_d3qn_job(
    python: str, base: Path, level: str, order: tuple[int, ...], device: str
) -> Job:
    output_root = base / "E1" / "d3qn"
    command = [
        python,
        str(ROOT / "Train_D3QN.py"),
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
        *launch_profiles.d3qn_behavior_cli_args(
            launch_profiles.SA_D3QN_REPAIR_PROFILE
        ),
        *launch_profiles.navigation_cli_args(
            launch_profiles.SA_D3QN_REPAIR_PROFILE
        ),
        *launch_profiles.reward_cli_args(
            launch_profiles.SA_D3QN_REPAIR_PROFILE
        ),
        "--a2g_blind",
        "--device",
        device,
    ]
    return Job(
        f"E1/d3qn/{level}",
        "E1",
        level,
        "d3qn",
        order,
        output_root,
        output_root / level / "d3qn",
        tuple(command),
        a2g_blind=True,
        launch_profile=launch_profiles.SA_D3QN_REPAIR_PROFILE.name,
    )


def _e1_capud_job(
    python: str, base: Path, level: str, order: tuple[int, ...], device: str
) -> Job:
    output_root = base / "E1" / "capud_ppo"
    command = [
        python,
        str(ROOT / "Train_CAPUD.py"),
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
        *launch_profiles.capud_behavior_cli_args(
            launch_profiles.CAPUD_PPO_PROFILE
        ),
        *launch_profiles.navigation_cli_args(
            launch_profiles.CAPUD_PPO_PROFILE
        ),
        *launch_profiles.reward_cli_args(
            launch_profiles.CAPUD_PPO_PROFILE
        ),
        "--device",
        device,
    ]
    return Job(
        f"E1/capud_ppo/{level}",
        "E1",
        level,
        "capud_ppo",
        order,
        output_root,
        output_root / "baseline" / level / "ppo",
        tuple(command),
        a2g_blind=True,
        launch_profile=launch_profiles.CAPUD_PPO_PROFILE.name,
    )


def _e1_mco_job(
    python: str, base: Path, level: str, order: tuple[int, ...]
) -> Job:
    output = base / "E1" / "mco_fixed_priga" / level
    command = (
        python,
        str(ROOT / "run_final_mco.py"),
        "--level",
        level,
        "--order",
        ",".join(str(node) for node in order),
        "--output",
        str(output),
    )
    return Job(
        f"E1/mco_fixed_priga/{level}",
        "E1_MCO",
        level,
        "deterministic_mco",
        order,
        output,
        output,
        command,
    )


def _e3_job(
    python: str,
    base: Path,
    level: str,
    order: tuple[int, ...],
    device: str,
    *,
    blind: bool,
) -> Job:
    label = "distance_tsp_blind" if blind else "distance_tsp_visible"
    output_root = base / "E3" / label
    command = _common_sinr(
        python, level, order, output_root, device, PROTOCOL.outage_budget_s
    )
    profile = _e3_ca_profile(blind=blind)
    command += [
        *launch_profiles.sinr_behavior_cli_args(profile),
        *launch_profiles.navigation_cli_args(profile),
        *launch_profiles.reward_cli_args(profile),
    ]
    if blind:
        command.append("--a2g_blind")
    return Job(
        f"E3/{label}/{level}",
        "E3",
        level,
        "ca_td3",
        order,
        output_root,
        output_root
        / profile.variant
        / level
        / "td3_bc",
        tuple(command),
        a2g_blind=blind,
        launch_profile=profile.name,
    )


def _e4a_job(
    python: str,
    base: Path,
    level: str,
    order: tuple[int, ...],
    device: str,
    budget: float,
) -> Job:
    label = f"qos{budget:g}"
    output_root = base / "E4A" / label
    command = _common_sinr(
        python, level, order, output_root, device, budget
    )
    command += _ca_flags()
    return Job(
        f"E4A/{label}/{level}",
        "E4A",
        level,
        "ca_td3",
        order,
        output_root,
        output_root
        / launch_profiles.CA_TD3_PROFILE.variant
        / level
        / "td3_bc",
        tuple(command),
        launch_profile=launch_profiles.CA_TD3_PROFILE.name,
    )


def build_jobs(
    *,
    python: str = sys.executable,
    base: Path | None = None,
    levels=LEVELS,
    groups=("E1", "E1_MCO", "E3", "E4A"),
    device: str = "cpu",
) -> list[Job]:
    base = (
        ROOT / "journal_results" / "e5-official-v12-common-guidance" / "components"
        if base is None
        else Path(base)
    )
    orders = load_orders()
    priga = orders["drm_ho"]
    distance = orders["distance_tsp_ca_td3"]
    jobs = []
    for level in levels:
        if "E1" in groups:
            jobs.extend(
                [
                    _e1_ca_job(
                        python, base, level, tuple(priga[level]["order"]), device
                    ),
                    _e1_d3qn_job(
                        python, base, level, tuple(priga[level]["order"]), device
                    ),
                    _e1_capud_job(
                        python, base, level, tuple(distance[level]["order"]), device
                    ),
                ]
            )
        if "E1_MCO" in groups:
            jobs.append(
                _e1_mco_job(
                    python, base, level, tuple(priga[level]["order"])
                )
            )
        if "E3" in groups:
            for blind in (False, True):
                jobs.append(
                    _e3_job(
                        python,
                        base,
                        level,
                        tuple(distance[level]["order"]),
                        device,
                        blind=blind,
                    )
                )
        if "E4A" in groups:
            for budget in QOS_BUDGETS:
                jobs.append(
                    _e4a_job(
                        python,
                        base,
                        level,
                        tuple(priga[level]["order"]),
                        device,
                        budget,
                    )
                )
    return jobs


@lru_cache(maxsize=1)
def _map_hashes() -> dict[str, str]:
    directory = Path(PROTOCOL.map_directory)
    return {
        name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
        for name in ("RadioMap_G2A.npz", "RadioMap_A2G.npz")
    }


def _command_value(command: tuple[str, ...], flag: str, default=None):
    try:
        return command[command.index(flag) + 1]
    except ValueError:
        return default


def _float_close(value, expected) -> bool:
    try:
        return np.isclose(float(value), float(expected), rtol=0.0, atol=1e-12)
    except (TypeError, ValueError):
        return False


def _protocol_matches(config: dict) -> bool:
    stored = config.get("protocol") or {}
    expected = json.loads(json.dumps(PROTOCOL.as_dict()))
    actual = json.loads(json.dumps(stored))
    expected.pop("map_directory", None)
    actual.pop("map_directory", None)
    return actual == expected


def validate_completed_job(job: Job, config: dict, eval_payload: dict, history) -> bool:
    if config.get("protocol_mode") != "final":
        return False
    if config.get("protocol_version") != PROTOCOL.version:
        return False
    if not _protocol_matches(config):
        return False
    if config.get("data_level") != job.level:
        return False
    if config.get("order") != list(job.order):
        return False
    if config.get("payloads_mb") != PROTOCOL.payloads(job.level).tolist():
        return False
    if int(config.get("seed", -1)) != PROTOCOL.training_seed:
        return False
    if config.get("map_hashes") != _map_hashes():
        return False
    if not _float_close(config.get("dist_max"), PROTOCOL.world_speed_max):
        return False
    if not _float_close(config.get("delta_t_s"), PROTOCOL.delta_t_s):
        return False
    bandwidth_mhz = config.get("bandwidth_mhz")
    if job.trainer == "deterministic_mco" and bandwidth_mhz is None:
        bandwidth_mhz = (config.get("protocol") or {}).get("bandwidth_mhz")
    if not _float_close(bandwidth_mhz, PROTOCOL.bandwidth_mhz):
        return False
    if config.get("qos_enforcement") != "continue":
        return False
    if config.get("qos_constraint") != "max_contiguous_outage":
        return False
    expected_algorithm = {
        "ca_td3": "td3_bc",
        "d3qn": "d3qn",
        "capud_ppo": "ppo",
        "deterministic_mco": "mco_deterministic",
    }[job.trainer]
    if config.get("algorithm") != expected_algorithm:
        return False

    if job.trainer == "deterministic_mco":
        if int(config.get("episodes", -1)) != 0:
            return False
        if int(config.get("training_episodes", -1)) != 0:
            return False
        if int(config.get("total_steps", -1)) != PROTOCOL.horizon_steps:
            return False
        return bool((job.actual_run_dir / "metrics.json").is_file())

    if int(config.get("episodes", -1)) != PROTOCOL.training_episodes:
        return False
    if int(config.get("total_steps", -1)) != PROTOCOL.horizon_steps:
        return False
    if not _float_close(config.get("gamma"), PROTOCOL.gamma):
        return False
    expected_w1 = float(_command_value(job.command, "--objective_w1", 0.5))
    expected_w2 = float(_command_value(job.command, "--objective_w2", 0.5))
    if not _float_close(config.get("objective_w1"), expected_w1):
        return False
    if not _float_close(config.get("objective_w2"), expected_w2):
        return False
    expected_variant = _command_value(
        job.command, "--variant", "baseline"
    )
    expected_steps = int(
        _command_value(job.command, "--map_neighborhood_steps", 1)
    )
    if config.get("variant") != expected_variant:
        return False
    if int(config.get("map_neighborhood_steps", 1)) != expected_steps:
        return False
    if config.get("preflight_success") is not True:
        return False
    if config.get("allow_preflight_failure") is not False:
        return False
    if config.get("preflight_allowed_failure") is not False:
        return False
    best = eval_payload.get("eval_best") or eval_payload.get("best")
    if not isinstance(best, dict) or not best:
        return False
    if best.get("episode") is None or int(best["episode"]) <= 0:
        return False
    if not eval_payload.get("history"):
        return False
    if "episode_rewards" not in history.files or "episode_guided" not in history.files:
        return False
    if np.asarray(history["episode_rewards"]).shape != (
        PROTOCOL.training_episodes,
    ):
        return False
    if np.asarray(history["episode_guided"]).shape != (
        PROTOCOL.training_episodes,
    ):
        return False

    expected_budget = float(
        _command_value(job.command, "--outage_max_s", PROTOCOL.outage_budget_s)
    )
    if not _float_close(config.get("outage_max_s"), expected_budget):
        return False
    expected_override = "--allow_qos_budget_override" in job.command
    if bool(config.get("allow_qos_budget_override", False)) != expected_override:
        return False
    expected_device = _command_value(job.command, "--device")
    if expected_device is not None and config.get("device") != expected_device:
        return False

    profile = _job_profile(job)
    return bool(
        profile is not None
        and launch_profiles.run_config_matches_profile(config, profile)
    )


def complete(job: Job) -> bool:
    run = job.actual_run_dir
    required = [run / "run_config.json", run / "eval_history.json"]
    if job.trainer == "deterministic_mco":
        required.append(run / "metrics.json")
    else:
        required.append(run / "training_history.npz")
    if not all(path.is_file() for path in required):
        return False
    try:
        config = json.loads((run / "run_config.json").read_text(encoding="utf-8"))
        eval_payload = json.loads((run / "eval_history.json").read_text(encoding="utf-8"))
        history = (
            None
            if job.trainer == "deterministic_mco"
            else np.load(run / "training_history.npz", allow_pickle=False)
        )
    except (OSError, ValueError, json.JSONDecodeError):
        return False
    return validate_completed_job(job, config, eval_payload, history)


def execute_job(job: Job, output_root: Path) -> dict:
    log_dir = output_root / "logs" / job.job_id.replace("/", "__")
    log_dir.mkdir(parents=True, exist_ok=True)
    log_path = log_dir / "stdout.log"
    env = os.environ.copy()
    env.update(
        {
            "PYTHONUNBUFFERED": "1",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "VECLIB_MAXIMUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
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
        "command": list(job.command),
        "returncode": int(result.returncode),
        "completed": bool(result.returncode == 0 and complete(job)),
        "elapsed_s": float(time.time() - started),
        "log": str(log_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--machine", default="local")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument(
        "--groups",
        nargs="+",
        choices=("E1", "E1_MCO", "E3", "E4A"),
        default=("E1", "E1_MCO", "E3", "E4A"),
    )
    parser.add_argument("--levels", nargs="+", choices=LEVELS, default=LEVELS)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--job", action="append")
    parser.add_argument("--plan_only", action="store_true")
    parser.add_argument(
        "--allow_partial_restart",
        action="store_true",
        help="Reuse a non-complete output directory after manual inspection.",
    )
    args = parser.parse_args()
    if args.workers <= 0:
        raise ValueError("workers must be positive")
    if args.device == "cuda" and args.workers > 3:
        raise ValueError(
            "the 6 GB CUDA worker is limited to three concurrent training jobs"
        )
    output_root = (
        ROOT
        / "journal_results"
        / "e5-official-v12-common-guidance"
        / "components"
        / args.machine
    )
    jobs = build_jobs(
        python=args.python,
        base=output_root,
        levels=tuple(args.levels),
        groups=tuple(args.groups),
        device=args.device,
    )
    if args.job:
        selected = set(args.job)
        jobs = [job for job in jobs if job.job_id in selected]
        missing = selected - {job.job_id for job in jobs}
        if missing:
            raise ValueError(f"unknown job IDs: {sorted(missing)}")
    pending = [job for job in jobs if not complete(job)]
    if not args.allow_partial_restart:
        partial = [
            str(job.actual_run_dir)
            for job in pending
            if job.actual_run_dir.exists()
            and any(job.actual_run_dir.iterdir())
        ]
        if partial:
            raise RuntimeError(
                "incomplete run directories already exist; archive or inspect "
                f"them first: {partial}"
            )
    output_root.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema": "final-components-v1",
        "machine": args.machine,
        "device": args.device,
        "protocol_version": PROTOCOL.version,
        "launch_profile_version": launch_profiles.PROFILE_VERSION,
        "source_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "order_cache_schema": ORDER_CACHE_SCHEMA,
        "order_source_fingerprint": order_source_fingerprint(),
        "workers": args.workers,
        "jobs": [
            {
                **asdict(job),
                "output_root": str(job.output_root),
                "actual_run_dir": str(job.actual_run_dir),
                "command": list(job.command),
                "complete": complete(job),
                "launch_profile_metadata": (
                    launch_profiles.profile_metadata(profile)
                    if (profile := _job_profile(job)) is not None
                    else None
                ),
            }
            for job in jobs
        ],
        "pending_count": len(pending),
    }
    (output_root / "components_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    if args.plan_only:
        print(json.dumps(manifest, indent=2, ensure_ascii=False))
        return

    lock = acquire_output_lock(output_root)
    results = []
    try:
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=args.workers
        ) as pool:
            futures = {
                pool.submit(execute_job, job, output_root): job for job in pending
            }
            for future in concurrent.futures.as_completed(futures):
                result = future.result()
                results.append(result)
                (output_root / "components_results.json").write_text(
                    json.dumps(results, indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )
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
    finally:
        release_output_lock(lock)
    raise SystemExit(0 if all(item["completed"] for item in results) else 1)


if __name__ == "__main__":
    main()
