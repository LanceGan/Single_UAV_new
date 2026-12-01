"""Run Mac-owned final-v6 training jobs with a continuous four-worker pool."""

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

from simulation_protocol import PROTOCOL


ROOT = Path(__file__).resolve().parent
OUTPUT_ROOT = ROOT / "journal_results" / "final-v6" / "mac"
ORDERS_PATH = ROOT / "journal_results" / "v6-e5" / "orders.json"
LEVELS = ("low", "medium", "high")


@dataclass(frozen=True)
class Job:
    job_id: str
    group: str
    level: str
    order: tuple[int, ...]
    output_root: Path
    actual_run_dir: Path
    command: tuple[str, ...]


def _orders():
    payload = json.loads(ORDERS_PATH.read_text(encoding="utf-8"))
    if payload.get("protocol_version") != PROTOCOL.version:
        raise ValueError("cached order protocol does not match the active protocol")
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


def _ca_flags():
    return [
        "--algorithm",
        "td3_bc",
        "--teacher",
        "mapguide",
        "--guide_prob",
        "0.5",
        "--guide_min_prob",
        "0.5",
        "--guided_warmup_episodes",
        "400",
        "--bc_weight",
        "1.0",
        "--bc_min_weight",
        "0.25",
        "--bc_decay_episodes",
        "600",
        "--demo_fraction",
        "0.25",
    ]


def _actual_run_dir(output_root: Path, level: str, algorithm: str):
    return output_root / "baseline" / level / algorithm


def build_jobs(python: str = sys.executable) -> list[Job]:
    orders = _orders()
    jobs: list[Job] = []

    e5_groups = (
        ("communication_tsp_ca_td3", "td3_bc"),
        ("eega_td3", "td3"),
        ("weighted_tsp_td3", "td3"),
    )
    for group, algorithm in e5_groups:
        for level in LEVELS:
            output_root = OUTPUT_ROOT / "E5" / group
            command = _common(
                python, level, orders[group][level]["order"], output_root
            )
            if algorithm == "td3_bc":
                command += _ca_flags()
            else:
                command += ["--algorithm", "td3"]
            jobs.append(
                Job(
                    job_id=f"E5/{group}/{level}",
                    group="E5",
                    level=level,
                    order=tuple(orders[group][level]["order"]),
                    output_root=output_root,
                    actual_run_dir=_actual_run_dir(output_root, level, algorithm),
                    command=tuple(command),
                )
            )

    for level in LEVELS:
        for label, w1, w2 in (
            ("w80-20", 0.8, 0.2),
            ("w20-80", 0.2, 0.8),
        ):
            output_root = OUTPUT_ROOT / "E4B" / label
            command = _common(
                python, level, orders["drm_ho"][level]["order"], output_root
            )
            command += _ca_flags()
            command += [
                "--objective_w1",
                str(w1),
                "--objective_w2",
                str(w2),
            ]
            jobs.append(
                Job(
                    job_id=f"E4B/{label}/{level}",
                    group="E4B",
                    level=level,
                    order=tuple(orders["drm_ho"][level]["order"]),
                    output_root=output_root,
                    actual_run_dir=_actual_run_dir(output_root, level, "td3_bc"),
                    command=tuple(command),
                )
            )
    return jobs


def complete(job: Job) -> bool:
    run = job.actual_run_dir
    if not (
        (run / "run_config.json").is_file()
        and (run / "eval_history.json").is_file()
        and (run / "training_history.npz").is_file()
    ):
        return False
    config = json.loads((run / "run_config.json").read_text(encoding="utf-8"))
    return (
        config.get("protocol_version") == PROTOCOL.version
        and int(config.get("episodes", -1)) == PROTOCOL.training_episodes
        and int(config.get("total_steps", -1)) == PROTOCOL.horizon_steps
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
        "completed": bool(result.returncode == 0 and complete(job)),
        "log": str(log_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--plan_only", action="store_true")
    parser.add_argument("--job", action="append", help="run only matching job IDs")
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
        "source_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "machine": "mac",
        "workers": args.workers,
        "jobs": [
            {
                **asdict(job),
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

    results = []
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
    failed = [item for item in results if not item["completed"]]
    raise SystemExit(1 if failed else 0)


if __name__ == "__main__":
    main()
