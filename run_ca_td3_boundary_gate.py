"""Run the controlled CA-TD3 boundary-projection short gate."""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import os
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from final_launch_profiles import (
    PROFILE_VERSION,
    run_config_matches_profile,
)
from run_final_e5 import (
    PIPELINES,
    ROOT,
    _protocol_map_hashes,
    build_command,
    order_source_fingerprint,
    pipeline_profile,
    run_dir,
)
from simulation_protocol import PROTOCOL


LEVELS = ("low", "medium", "high")
CA_PIPELINES = ("drm_ho", "distance_tsp_ca_td3")
EPISODES = 100
EVAL_INTERVAL = 5
DEFAULT_GUARD_MARGIN_M = 0.0
DEFAULT_ROOT = (
    ROOT / "journal_results" / "e5-ca-td3-boundary-guard-v1" / "learning"
)
ORDERS_PATH = (
    ROOT
    / "journal_results"
    / "e5-official-v12-common-guidance"
    / "orders.json"
)


@dataclass(frozen=True)
class BoundaryJob:
    pipeline_id: str
    level: str
    episodes: int
    order: tuple[int, ...]
    output: Path
    command: tuple[str, ...]
    launch_profile: str
    guard_margin_m: float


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


def load_orders() -> dict[str, dict[str, dict]]:
    payload = json.loads(ORDERS_PATH.read_text(encoding="utf-8"))
    if payload.get("protocol_version") != PROTOCOL.version:
        raise ValueError("CA-TD3 order cache has a stale protocol version")
    if payload.get("launch_profile_version") != PROFILE_VERSION:
        raise ValueError("CA-TD3 order cache has a stale launch profile version")
    if payload.get("source_fingerprint") != order_source_fingerprint():
        raise ValueError("CA-TD3 order cache has a stale source fingerprint")
    return payload["orders"]


def build_jobs(
    *,
    output_root: Path = DEFAULT_ROOT,
    python: str = sys.executable,
    device: str = "cpu",
    episodes: int = EPISODES,
    guard_margin_m: float = DEFAULT_GUARD_MARGIN_M,
    levels=LEVELS,
    pipelines=CA_PIPELINES,
    orders=None,
) -> list[BoundaryJob]:
    if episodes <= 0:
        raise ValueError("episodes must be positive")
    if guard_margin_m < 0.0:
        raise ValueError("guard_margin_m must be non-negative")
    output_root = Path(output_root)
    orders = load_orders() if orders is None else orders
    selected = {
        pipeline.pipeline_id: pipeline
        for pipeline in PIPELINES
        if pipeline.pipeline_id in pipelines
    }
    missing = set(pipelines) - set(selected)
    if missing:
        raise ValueError(f"unknown CA-TD3 pipelines: {sorted(missing)}")

    jobs = []
    for pipeline_id in pipelines:
        pipeline = selected[pipeline_id]
        profile = pipeline_profile(pipeline)
        for level in levels:
            order = tuple(
                int(node) for node in orders[pipeline_id][level]["order"]
            )
            base = output_root / pipeline_id
            output = run_dir(output_root, pipeline, level)
            command = build_command(
                pipeline=pipeline,
                level=level,
                order=list(order),
                output=output,
                base=base,
                python=python,
                device=device,
            )
            command = _replace_option(
                command,
                "--episodes",
                str(episodes),
            )
            command = _replace_option(
                command,
                "--eval_interval",
                str(EVAL_INTERVAL),
            )
            command.extend(
                [
                    "--boundary_heading_projection",
                    "--boundary_guard_margin_m",
                    str(guard_margin_m),
                ]
            )
            jobs.append(
                BoundaryJob(
                    pipeline_id=pipeline_id,
                    level=level,
                    episodes=int(episodes),
                    order=order,
                    output=output,
                    command=tuple(command),
                    launch_profile=profile.name,
                    guard_margin_m=float(guard_margin_m),
                )
            )
    return jobs


def _contract_ok(config: dict, job: BoundaryJob) -> bool:
    pipeline = next(
        item for item in PIPELINES if item.pipeline_id == job.pipeline_id
    )
    return bool(
        config.get("protocol_mode") == "final"
        and config.get("protocol_version") == PROTOCOL.version
        and config.get("map_hashes") == _protocol_map_hashes()
        and int(config.get("episodes", -1)) == job.episodes
        and int(config.get("eval_interval", -1)) == EVAL_INTERVAL
        and config.get("order") == list(job.order)
        and config.get("payloads_mb") == PROTOCOL.payloads(job.level).tolist()
        and bool(config.get("boundary_heading_projection")) is True
        and float(config.get("boundary_guard_margin_m", -1.0))
        == job.guard_margin_m
        and run_config_matches_profile(config, pipeline_profile(pipeline))
    )


def inspect_result(job: BoundaryJob, returncode: int, elapsed_s: float) -> dict:
    result = {
        "job_id": f"{job.pipeline_id}/{job.level}",
        "pipeline_id": job.pipeline_id,
        "level": job.level,
        "episodes": job.episodes,
        "guard_margin_m": job.guard_margin_m,
        "order": list(job.order),
        "output": str(job.output),
        "returncode": int(returncode),
        "elapsed_s": float(elapsed_s),
        "status": "process_failed",
    }
    config_path = job.output / "run_config.json"
    eval_path = job.output / "eval_history.json"
    training_path = job.output / "training_history.npz"
    if (
        returncode != 0
        or not config_path.is_file()
        or not eval_path.is_file()
        or not training_path.is_file()
    ):
        return result
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
        payload = json.loads(eval_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, json.JSONDecodeError):
        result["status"] = "invalid_output"
        return result
    if not _contract_ok(config, job):
        result["status"] = "contract_mismatch"
        return result

    history = list(payload.get("history") or [])
    best = payload.get("eval_best") or payload.get("best") or {}
    if not history or not best or int(best.get("episode", 0) or 0) <= 0:
        result["status"] = "incomplete_evaluation"
        return result

    task_time = float(best.get("task_time_s", 0.0))
    transmission_delay = float(best.get("transmission_delay_s", 0.0))
    trajectory_steps = int(best.get("trajectory_steps", 0) or 0)
    boundary_violations = int(best.get("boundary_violations", 0) or 0)
    result.update(
        {
            "status": "completed",
            "last_evaluated_episode": int(history[-1]["episode"]),
            "latest_visited": int(
                history[-1].get("visited_inspection_points", 0) or 0
            ),
            "max_visited": max(
                int(item.get("visited_inspection_points", 0) or 0)
                for item in history
            ),
            "eval_best_episode": int(best["episode"]),
            "eval_best_mission_complete": bool(
                best.get("mission_complete")
            ),
            "eval_best_qos_feasible": bool(best.get("qos_feasible")),
            "eval_best_visited": int(
                best.get("visited_inspection_points", 0) or 0
            ),
            "eval_best_uploaded_mb": float(best.get("uploaded_mb", 0.0)),
            "eval_best_task_time_s": task_time,
            "eval_best_transmission_delay_s": transmission_delay,
            "eval_best_t_plus_tau_s": task_time + transmission_delay,
            "eval_best_max_contiguous_outage_s": float(
                best.get(
                    "max_continuous_outage_s",
                    best.get("outage_time_s", 0.0),
                )
            ),
            "eval_best_flight_distance_m": float(
                best.get("flight_distance_m", 0.0)
            ),
            "eval_best_average_speed_mps": float(
                best.get("average_speed_mps", 0.0)
            ),
            "eval_best_boundary_violations": boundary_violations,
            "eval_best_boundary_fraction": (
                boundary_violations / trajectory_steps
                if trajectory_steps
                else None
            ),
        }
    )
    return result


def execute(job: BoundaryJob) -> dict:
    job.output.mkdir(parents=True, exist_ok=True)
    log_path = job.output / "stdout.log"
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
        process = subprocess.run(
            job.command,
            cwd=ROOT,
            stdout=stream,
            stderr=subprocess.STDOUT,
            text=True,
            env=env,
        )
    return inspect_result(job, process.returncode, time.time() - started)


def write_summary(
    results: list[dict],
    output_root: Path,
    guard_margin_m: float,
):
    output_root.mkdir(parents=True, exist_ok=True)
    columns = (
        "job_id",
        "status",
        "returncode",
        "elapsed_s",
        "pipeline_id",
        "level",
        "guard_margin_m",
        "order",
        "last_evaluated_episode",
        "latest_visited",
        "max_visited",
        "eval_best_episode",
        "eval_best_mission_complete",
        "eval_best_qos_feasible",
        "eval_best_visited",
        "eval_best_uploaded_mb",
        "eval_best_task_time_s",
        "eval_best_transmission_delay_s",
        "eval_best_t_plus_tau_s",
        "eval_best_max_contiguous_outage_s",
        "eval_best_flight_distance_m",
        "eval_best_average_speed_mps",
        "eval_best_boundary_violations",
        "eval_best_boundary_fraction",
        "output",
    )
    payload = {
        "schema": "ca-td3-boundary-gate-v1",
        "protocol_version": PROTOCOL.version,
        "base_launch_profile_version": PROFILE_VERSION,
        "candidate_override": {
            "boundary_heading_projection": True,
            "guard_margin_m": float(guard_margin_m),
            "safe_fallback": "current-target bearing",
        },
        "episodes": EPISODES,
        "evaluation_interval": EVAL_INTERVAL,
        "order_source_fingerprint": order_source_fingerprint(),
        "comparison": (
            "Only CA-TD3 boundary-safe heading projection is added. All "
            "other v12 reward, map, action, speed, and order settings remain "
            "unchanged."
        ),
        "baseline_roots": {
            "drm_ho": str(
                ROOT
                / "journal_results"
                / "e5-drm-speed-boundary-gate-v1"
                / "learning"
            ),
            "distance_tsp_ca_td3": str(
                ROOT
                / "journal_results"
                / "e5-v12-other-learning-gates"
                / "learning"
            ),
        },
        "results": results,
    }
    (output_root / "summary.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    with (output_root / "summary.csv").open(
        "w",
        encoding="utf-8",
        newline="",
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        for result in results:
            row = dict(result)
            row["order"] = ",".join(str(node) for node in row.get("order", ()))
            writer.writerow({column: row.get(column) for column in columns})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--parallel", type=int, default=6)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    parser.add_argument("--episodes", type=int, default=EPISODES)
    parser.add_argument(
        "--guard-margin-m",
        type=float,
        default=DEFAULT_GUARD_MARGIN_M,
    )
    parser.add_argument("--level", action="append", choices=LEVELS)
    parser.add_argument("--pipeline", action="append", choices=CA_PIPELINES)
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()

    output_root = args.output_root.resolve()
    levels = tuple(args.level or LEVELS)
    pipelines = tuple(args.pipeline or CA_PIPELINES)
    jobs = build_jobs(
        output_root=output_root,
        python=args.python,
        device=args.device,
        episodes=args.episodes,
        guard_margin_m=args.guard_margin_m,
        levels=levels,
        pipelines=pipelines,
    )
    manifest = {
        "schema": "ca-td3-boundary-manifest-v1",
        "protocol_version": PROTOCOL.version,
        "base_launch_profile_version": PROFILE_VERSION,
        "episodes": args.episodes,
        "evaluation_interval": EVAL_INTERVAL,
        "guard_margin_m": args.guard_margin_m,
        "order_source_fingerprint": order_source_fingerprint(),
        "jobs": [
            {
                **asdict(job),
                "output": str(job.output),
                "command": list(job.command),
            }
            for job in jobs
        ],
    }
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    if args.plan_only:
        print(json.dumps(manifest, indent=2, ensure_ascii=False))
        return
    if args.parallel <= 0:
        raise ValueError("parallel must be positive")

    results = []
    with concurrent.futures.ThreadPoolExecutor(
        max_workers=args.parallel
    ) as executor:
        futures = {executor.submit(execute, job): job for job in jobs}
        for future in concurrent.futures.as_completed(futures):
            result = future.result()
            results.append(result)
            write_summary(results, output_root, args.guard_margin_m)
            print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
