"""Run a controlled 8D current-state / 14D compressed-lookahead gate."""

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

import final_sequences
from run_final_e5 import (
    PIPELINES,
    ROOT,
    _protocol_map_hashes,
    build_command,
    order_source_fingerprint,
)
from simulation_protocol import PROTOCOL


LEVELS = ("low", "medium", "high")
ARMS = {
    "A": {"variant": "A", "map_neighborhood_steps": 1, "state_dim": 8},
    "AB": {"variant": "AB", "map_neighborhood_steps": 5, "state_dim": 14},
}
EPISODES = 100
EVAL_INTERVAL = 5
DEFAULT_ROOT = (
    ROOT
    / "journal_results"
    / "e5-corrected-lookahead-ab-v1"
)


@dataclass(frozen=True)
class AblationJob:
    arm: str
    level: str
    episodes: int
    order: tuple[int, ...]
    output: Path
    command: tuple[str, ...]
    variant: str
    map_neighborhood_steps: int
    state_dim: int
    contiguous_outage_weight: float
    a2g_potential_weight: float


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


def solve_orders() -> dict[str, list[int]]:
    orders = {}
    for level in LEVELS:
        order, _meta = final_sequences.solve_final_priga(
            level,
            seed=PROTOCOL.training_seed,
        )
        orders[level] = [int(node) for node in order]
    return orders


def build_jobs(
    *,
    output_root: Path = DEFAULT_ROOT,
    python: str = sys.executable,
    device: str = "cpu",
    episodes: int = EPISODES,
    levels=LEVELS,
    arms=("A", "AB"),
    orders=None,
    contiguous_outage_weight: float = 0.0,
    a2g_potential_weight: float = 0.0,
) -> list[AblationJob]:
    output_root = Path(output_root)
    if episodes <= 0:
        raise ValueError("episodes must be positive")
    orders = solve_orders() if orders is None else orders
    pipeline = next(item for item in PIPELINES if item.pipeline_id == "drm_ho")
    jobs = []
    for arm in arms:
        if arm not in ARMS:
            raise ValueError(f"unknown lookahead arm: {arm!r}")
        spec = ARMS[arm]
        for level in levels:
            order = tuple(int(node) for node in orders[level])
            base = output_root / arm / pipeline.pipeline_id
            output = base / spec["variant"] / level / "td3_bc"
            command = build_command(
                pipeline=pipeline,
                level=level,
                order=list(order),
                output=output,
                base=base,
                python=python,
                device=device,
            )
            for flag, value in (
                ("--episodes", episodes),
                ("--eval_interval", EVAL_INTERVAL),
                ("--variant", spec["variant"]),
                (
                    "--map_neighborhood_steps",
                    spec["map_neighborhood_steps"],
                ),
            ):
                command = _replace_option(command, flag, str(value))
            for flag, value in (
                ("--contiguous_outage_weight", contiguous_outage_weight),
                ("--a2g_potential_weight", a2g_potential_weight),
            ):
                command = _replace_option(command, flag, str(value))
            jobs.append(
                AblationJob(
                    arm=arm,
                    level=level,
                    episodes=episodes,
                    order=order,
                    output=output,
                    command=tuple(command),
                    variant=spec["variant"],
                    map_neighborhood_steps=spec["map_neighborhood_steps"],
                    state_dim=spec["state_dim"],
                    contiguous_outage_weight=float(
                        contiguous_outage_weight
                    ),
                    a2g_potential_weight=float(a2g_potential_weight),
                )
            )
    return jobs


def inspect_result(
    job: AblationJob,
    returncode: int,
    elapsed_s: float,
) -> dict:
    result = {
        "job_id": f"{job.arm}/{job.level}",
        "arm": job.arm,
        "level": job.level,
        "episodes": job.episodes,
        "variant": job.variant,
        "map_neighborhood_steps": job.map_neighborhood_steps,
        "expected_state_dim": job.state_dim,
        "contiguous_outage_weight": job.contiguous_outage_weight,
        "a2g_potential_weight": job.a2g_potential_weight,
        "order": list(job.order),
        "output": str(job.output),
        "returncode": int(returncode),
        "elapsed_s": float(elapsed_s),
        "status": "process_failed",
    }
    config_path = job.output / "run_config.json"
    history_path = job.output / "eval_history.json"
    if (
        returncode != 0
        or not config_path.is_file()
        or not history_path.is_file()
    ):
        return result
    try:
        config = json.loads(config_path.read_text(encoding="utf-8"))
        payload = json.loads(history_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, json.JSONDecodeError):
        result["status"] = "invalid_output"
        return result
    protocol = config.get("protocol") or {}
    contract_ok = (
        config.get("protocol_mode") == "final"
        and config.get("protocol_version") == PROTOCOL.version
        and protocol.get("payload_medium_mb")
        == list(PROTOCOL.payload_medium_mb)
        and config.get("map_hashes") == _protocol_map_hashes()
        and int(config.get("episodes", -1)) == job.episodes
        and int(config.get("eval_interval", -1)) == EVAL_INTERVAL
        and config.get("order") == list(job.order)
        and config.get("payloads_mb") == PROTOCOL.payloads(job.level).tolist()
        and config.get("variant") == job.variant
        and int(config.get("map_neighborhood_steps", 1))
        == job.map_neighborhood_steps
        and int(config.get("state_dim", -1)) == job.state_dim
        and float(
            (config.get("reward_parameters") or {}).get(
                "contiguous_outage_weight",
                0.0,
            )
        )
        == job.contiguous_outage_weight
        and float(
            (config.get("reward_parameters") or {}).get(
                "a2g_potential_weight",
                0.0,
            )
        )
        == job.a2g_potential_weight
        and config.get("teacher") == "none"
        and float(config.get("guide_prob", -1.0)) == 0.0
        and int(config.get("target_bearing_pretrain_updates", -1)) == 0
        and float(config.get("target_bearing_anchor_weight", -1.0)) == 0.0
    )
    if not contract_ok:
        result["status"] = "contract_mismatch"
        return result
    history = list(payload.get("history") or [])
    best = payload.get("eval_best") or payload.get("best") or {}
    if not history or not best:
        result["status"] = "incomplete_evaluation"
        return result
    visited = [
        int(item.get("visited_inspection_points", 0) or 0)
        for item in history
    ]
    result.update(
        {
            "status": "completed",
            "last_evaluated_episode": int(history[-1]["episode"]),
            "latest_visited": visited[-1],
            "max_visited": max(visited),
            "eval_best_episode": int(best["episode"]),
            "eval_best_mission_complete": bool(
                best.get("mission_complete")
            ),
            "eval_best_qos_feasible": bool(best.get("qos_feasible")),
            "eval_best_visited": int(
                best.get("visited_inspection_points", 0)
            ),
            "eval_best_uploaded_mb": float(best.get("uploaded_mb", 0.0)),
            "eval_best_task_time_s": float(best.get("task_time_s", 0.0)),
            "eval_best_transmission_delay_s": float(
                best.get("transmission_delay_s", 0.0)
            ),
            "eval_best_max_contiguous_outage_s": float(
                best.get("outage_time_s", 0.0)
            ),
            "eval_best_high_outage_time_fraction": float(
                best.get("high_outage_time_fraction", 0.0)
            ),
            "eval_best_outage_region_distance_m": float(
                best.get("outage_region_distance_m", 0.0)
            ),
            "eval_best_mean_upload_rate_mb_s": float(
                best.get("mean_upload_rate_mb_s", 0.0)
            ),
        }
    )
    result["eval_best_t_plus_tau_s"] = (
        result["eval_best_task_time_s"]
        + result["eval_best_transmission_delay_s"]
    )
    return result


def execute(job: AblationJob) -> dict:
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


def write_summary(results: list[dict], output_root: Path) -> None:
    output_root.mkdir(parents=True, exist_ok=True)
    columns = (
        "job_id",
        "status",
        "returncode",
        "elapsed_s",
        "arm",
        "level",
        "variant",
        "state_dim",
        "map_neighborhood_steps",
        "contiguous_outage_weight",
        "a2g_potential_weight",
        "order",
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
        "eval_best_high_outage_time_fraction",
        "eval_best_outage_region_distance_m",
        "eval_best_mean_upload_rate_mb_s",
        "output",
    )
    payload = {
        "schema": "lookahead-ab-gate-v1",
        "protocol_version": PROTOCOL.version,
        "episodes": (
            results[0].get("episodes", EPISODES) if results else EPISODES
        ),
        "evaluation_interval": EVAL_INTERVAL,
        "order_source_fingerprint": order_source_fingerprint(),
        "comparison": (
            "Same seed, order, payload, reward, speed floor, and no pretraining; "
            "lookahead arms differ only in state layout and map-neighborhood "
            "steps. Current contiguous_outage_weight="
            f"{results[0].get('contiguous_outage_weight', 0.0) if results else 0.0}; "
            "a2g_potential_weight="
            f"{results[0].get('a2g_potential_weight', 0.0) if results else 0.0}."
        ),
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
            row["state_dim"] = row.pop("expected_state_dim", None)
            row["order"] = ",".join(str(node) for node in row["order"])
            writer.writerow({key: row.get(key) for key in columns})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--parallel", type=int, default=3)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    parser.add_argument("--episodes", type=int, default=EPISODES)
    parser.add_argument("--arm", action="append", choices=tuple(ARMS))
    parser.add_argument("--level", action="append", choices=LEVELS)
    parser.add_argument("--contiguous-outage-weight", type=float, default=0.0)
    parser.add_argument("--a2g-potential-weight", type=float, default=0.0)
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    output_root = args.output_root.resolve()
    levels = tuple(args.level or LEVELS)
    arms = tuple(args.arm or tuple(ARMS))
    orders = solve_orders()
    jobs = build_jobs(
        output_root=output_root,
        python=args.python,
        device=args.device,
        episodes=args.episodes,
        levels=levels,
        arms=arms,
        orders=orders,
        contiguous_outage_weight=args.contiguous_outage_weight,
        a2g_potential_weight=args.a2g_potential_weight,
    )
    manifest = {
        "schema": "lookahead-ab-manifest-v1",
        "protocol_version": PROTOCOL.version,
        "episodes": args.episodes,
        "evaluation_interval": EVAL_INTERVAL,
        "orders": orders,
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
            write_summary(results, output_root)
            print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
