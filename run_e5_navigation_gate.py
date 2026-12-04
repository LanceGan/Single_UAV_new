"""Run a bounded low-load navigation gate before formal E5 training."""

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
    profile_metadata,
    run_config_matches_profile,
)
from run_final_e5 import (
    ORDER_CACHE_SCHEMA,
    PIPELINES,
    ROOT,
    _protocol_map_hashes,
    build_command,
    order_source_fingerprint,
    pipeline_profile,
    run_dir,
)
from simulation_protocol import PROTOCOL


GATE_EPISODES = 100
GATE_EVAL_INTERVAL = 5
GATE_ROOT = (
    ROOT / "journal_results" / "e5-official-v6-map-aware" / "full-mission-gates-v1"
)
ORDERS_PATH = ROOT / "journal_results" / "e5-official-v6-map-aware" / "orders.json"
GATE_PIPELINES = (
    "drm_ho",
    "communication_tsp_ca_td3",
    "distance_tsp_ca_td3",
    "eega_td3",
    "capud_g2a_tsp_ppo",
    "sa_d3qn",
)


@dataclass(frozen=True)
class GateJob:
    job_id: str
    pipeline_id: str
    level: str
    output: Path
    command: tuple[str, ...]
    launch_profile: str


def _load_orders() -> dict:
    payload = json.loads(ORDERS_PATH.read_text(encoding="utf-8"))
    if payload.get("protocol_version") != PROTOCOL.version:
        raise ValueError("cached order protocol is stale")
    if payload.get("launch_profile_version") != PROFILE_VERSION:
        raise ValueError("cached order launch profile is stale")
    if payload.get("cache_schema") != ORDER_CACHE_SCHEMA:
        raise ValueError("cached order schema is stale")
    if payload.get("source_fingerprint") != order_source_fingerprint():
        raise ValueError("cached order source fingerprint is stale")
    return payload["orders"]


def _replace_option(command: list[str], flag: str, value: str) -> list[str]:
    result = list(command)
    try:
        index = result.index(flag)
    except ValueError as exc:
        raise ValueError(f"command is missing required option {flag}") from exc
    if index + 1 >= len(result):
        raise ValueError(f"command option {flag} has no value")
    result[index + 1] = str(value)
    return result


def _pipeline(pipeline_id: str):
    try:
        return next(
            pipeline
            for pipeline in PIPELINES
            if pipeline.pipeline_id == pipeline_id
        )
    except StopIteration as exc:
        raise ValueError(f"unknown E5 pipeline: {pipeline_id!r}") from exc


def build_jobs(
    *,
    python: str = sys.executable,
    device: str = "cpu",
    pipelines=GATE_PIPELINES,
    levels=("low",),
    gate_root: Path | None = None,
    orders=None,
) -> list[GateJob]:
    gate_root = Path(GATE_ROOT if gate_root is None else gate_root)
    orders = _load_orders() if orders is None else orders
    jobs = []
    for pipeline_id in pipelines:
        pipeline = _pipeline(pipeline_id)
        profile = pipeline_profile(pipeline)
        for level in levels:
            order = [
                int(node)
                for node in orders[pipeline_id][level]["order"]
            ]
            output = run_dir(gate_root, pipeline, level)
            command = build_command(
                pipeline=pipeline,
                level=level,
                order=order,
                output=output,
                base=gate_root / pipeline.pipeline_id,
                python=python,
                device=device,
            )
            command = _replace_option(
                command,
                "--episodes",
                str(GATE_EPISODES),
            )
            command = _replace_option(
                command,
                "--eval_interval",
                str(GATE_EVAL_INTERVAL),
            )
            jobs.append(
                GateJob(
                    job_id=f"{pipeline_id}/{level}",
                    pipeline_id=pipeline_id,
                    level=level,
                    output=output,
                    command=tuple(command),
                    launch_profile=profile.name,
                )
            )
    return jobs


def classify_gate(history: list[dict]) -> dict:
    """Classify navigation progress without requiring full QoS feasibility."""
    online = [
        item
        for item in history
        if int(item.get("episode", 0) or 0) > 0
    ]
    if not online:
        return {
            "gate_status": "no_online_evaluation",
            "max_visited": 0,
            "latest_visited": 0,
            "last_evaluated_episode": None,
        }
    visited = [
        int(item.get("visited_inspection_points", 0) or 0)
        for item in online
    ]
    max_visited = max(visited)
    latest_visited = visited[-1]
    if max_visited >= 8 and latest_visited >= 8:
        gate_status = "pass"
    elif max_visited >= 8:
        gate_status = "regressed"
    else:
        gate_status = "fail"
    return {
        "gate_status": gate_status,
        "max_visited": max_visited,
        "latest_visited": latest_visited,
        "last_evaluated_episode": int(online[-1]["episode"]),
    }


def inspect_result(job: GateJob, returncode: int, elapsed_s: float) -> dict:
    run = job.output
    config_path = run / "run_config.json"
    eval_path = run / "eval_history.json"
    result = {
        "job_id": job.job_id,
        "pipeline_id": job.pipeline_id,
        "level": job.level,
        "launch_profile": job.launch_profile,
        "output": str(run),
        "returncode": int(returncode),
        "elapsed_s": float(elapsed_s),
        "gate_status": "failed_process",
    }
    if returncode != 0 or not config_path.is_file() or not eval_path.is_file():
        return result
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
        payload = json.loads(eval_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, json.JSONDecodeError):
        result["gate_status"] = "invalid_output"
        return result
    profile = pipeline_profile(_pipeline(job.pipeline_id))
    if (
        config.get("protocol_version") != PROTOCOL.version
        or config.get("map_hashes") != _protocol_map_hashes()
        or int(config.get("episodes", -1)) != GATE_EPISODES
        or not run_config_matches_profile(config, profile)
    ):
        result["gate_status"] = "invalid_protocol_or_profile"
        return result
    history = payload.get("history", [])
    best = payload.get("eval_best") or payload.get("best") or {}
    best_episode = best.get("episode")
    if best_episode is None or int(best_episode) <= 0:
        result["gate_status"] = "invalid_online_selection"
        return result
    result.update(classify_gate(history))
    result.update(
        {
            "eval_best_episode": best_episode,
            "eval_best_mission_complete": best.get("mission_complete"),
            "eval_best_qos_feasible": best.get("qos_feasible"),
            "eval_best_visited": best.get("visited_inspection_points"),
            "eval_best_uploaded_mb": best.get("uploaded_mb"),
            "eval_best_task_time_s": best.get("task_time_s"),
            "eval_best_transmission_delay_s": best.get(
                "transmission_delay_s"
            ),
            "eval_best_max_contiguous_outage_s": best.get(
                "max_continuous_outage_s",
                best.get("outage_time_s"),
            ),
            "eval_best_mean_g2a_outage_probability": best.get(
                "mean_g2a_outage_probability"
            ),
            "eval_best_high_outage_time_fraction": best.get(
                "high_outage_time_fraction"
            ),
            "eval_best_outage_region_distance_m": best.get(
                "outage_region_distance_m"
            ),
            "eval_best_mean_upload_rate_mb_s": best.get(
                "mean_upload_rate_mb_s"
            ),
            "eval_best_high_rate_upload_time_fraction": best.get(
                "high_rate_upload_time_fraction"
            ),
            "eval_best_mean_upload_a2g_snr_db": best.get(
                "mean_upload_a2g_snr_db"
            ),
            "eval_best_termination_reason": best.get("termination_reason"),
            "eval_best_checkpoint_present": _checkpoint_present(
                config,
                run,
            ),
        }
    )
    return result


def _checkpoint_present(config: dict, run: Path) -> bool:
    algorithm = config.get("algorithm")
    if algorithm == "d3qn":
        return (run / "models" / "d3qn_eval_best.pt").is_file()
    prefix = {
        "td3_bc": "td3_bc_td3_actor",
        "td3": "td3_td3_actor",
        "ppo": "ppo_ppo_actor",
    }.get(algorithm)
    return bool(
        prefix
        and (run / "models" / f"{prefix}eval_best.pth").is_file()
    )


def execute(job: GateJob) -> dict:
    job.output.mkdir(parents=True, exist_ok=True)
    log_path = job.output / "stdout.log"
    environment = os.environ.copy()
    environment.update(
        {
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "VECLIB_MAXIMUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
            "PYTHONUNBUFFERED": "1",
        }
    )
    started = time.time()
    with log_path.open("a", encoding="utf-8") as log:
        log.write("$ " + " ".join(job.command) + "\n")
        log.flush()
        process = subprocess.run(
            job.command,
            cwd=ROOT,
            stdout=log,
            stderr=subprocess.STDOUT,
            text=True,
            env=environment,
        )
    return inspect_result(
        job,
        process.returncode,
        time.time() - started,
    )


def _write_summary(
    results: list[dict],
    gate_root: Path,
    levels: tuple[str, ...] = ("low",),
) -> None:
    gate_root.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": "e5-navigation-gate-v1",
        "protocol_version": PROTOCOL.version,
        "launch_profile_version": PROFILE_VERSION,
        "episodes": GATE_EPISODES,
        "evaluation_interval": GATE_EVAL_INTERVAL,
        "levels": list(levels),
        "gate_root": str(gate_root.resolve()),
        "order_source_fingerprint": order_source_fingerprint(),
        "results": results,
    }
    (gate_root / "gate_summary.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    columns = (
        "job_id",
        "gate_status",
        "returncode",
        "elapsed_s",
        "max_visited",
        "latest_visited",
        "last_evaluated_episode",
        "eval_best_episode",
        "eval_best_mission_complete",
        "eval_best_qos_feasible",
        "eval_best_visited",
        "eval_best_uploaded_mb",
        "eval_best_task_time_s",
        "eval_best_max_contiguous_outage_s",
        "eval_best_mean_g2a_outage_probability",
        "eval_best_high_outage_time_fraction",
        "eval_best_outage_region_distance_m",
        "eval_best_mean_upload_rate_mb_s",
        "eval_best_high_rate_upload_time_fraction",
        "eval_best_mean_upload_a2g_snr_db",
        "eval_best_termination_reason",
        "eval_best_checkpoint_present",
        "output",
    )
    with (gate_root / "gate_summary.csv").open(
        "w",
        encoding="utf-8",
        newline="",
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        for result in results:
            writer.writerow({key: result.get(key) for key in columns})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pipeline",
        action="append",
        choices=GATE_PIPELINES,
        help="run only selected gate pipelines; repeat to select several",
    )
    parser.add_argument(
        "--level",
        action="append",
        choices=("low", "medium", "high"),
        help="run only selected load levels; repeat to select several",
    )
    parser.add_argument(
        "--gate-root",
        type=Path,
        default=GATE_ROOT,
    )
    parser.add_argument("--parallel", type=int, default=4)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    parser.add_argument("--plan_only", action="store_true")
    parser.add_argument("--allow_partial_restart", action="store_true")
    args = parser.parse_args()
    if args.parallel <= 0:
        raise ValueError("parallel must be positive")
    selected = tuple(args.pipeline or GATE_PIPELINES)
    selected_levels = tuple(args.level or ("low",))
    gate_root = args.gate_root.resolve()
    jobs = build_jobs(
        python=args.python,
        device=args.device,
        pipelines=selected,
        levels=selected_levels,
        gate_root=gate_root,
    )
    manifest = {
        "schema": "e5-navigation-gate-manifest-v1",
        "protocol_version": PROTOCOL.version,
        "launch_profile_version": PROFILE_VERSION,
        "episodes": GATE_EPISODES,
        "evaluation_interval": GATE_EVAL_INTERVAL,
        "order_source_fingerprint": order_source_fingerprint(),
        "device": args.device,
        "levels": list(selected_levels),
        "gate_root": str(gate_root),
        "jobs": [
            {
                **asdict(job),
                "output": str(job.output),
                "command": list(job.command),
                "launch_profile_metadata": profile_metadata(
                    job.launch_profile
                ),
            }
            for job in jobs
        ],
    }
    gate_root.mkdir(parents=True, exist_ok=True)
    (gate_root / "gate_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    if args.plan_only:
        print(json.dumps(manifest, indent=2, ensure_ascii=False))
        return
    partial = [
        str(job.output)
        for job in jobs
        if job.output.exists() and any(job.output.iterdir())
    ]
    if partial and not args.allow_partial_restart:
        raise RuntimeError(
            "gate output directories already contain files; archive or "
            f"inspect them first: {partial}"
        )

    results = []
    with concurrent.futures.ThreadPoolExecutor(
        max_workers=args.parallel
    ) as executor:
        futures = {executor.submit(execute, job): job for job in jobs}
        for future in concurrent.futures.as_completed(futures):
            result = future.result()
            results.append(result)
            _write_summary(results, gate_root, selected_levels)
            print(
                json.dumps(
                    {
                        "job_id": result["job_id"],
                        "gate_status": result["gate_status"],
                        "returncode": result["returncode"],
                        "elapsed_s": result["elapsed_s"],
                    }
                ),
                flush=True,
            )
    _write_summary(results, gate_root, selected_levels)
    raise SystemExit(
        0
        if all(result.get("returncode") == 0 for result in results)
        else 1
    )


if __name__ == "__main__":
    main()
