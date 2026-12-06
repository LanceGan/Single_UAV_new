"""Run the DRM-HO short-run scan over QoS budgets."""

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

from qos_scan import QOS_BUDGETS_S, schedule_for_qos
from run_final_e5 import PIPELINES, ROOT, build_command, run_dir


LEVELS = ("low", "medium", "high")
EPISODES = 100
EVAL_INTERVAL = 5
DEFAULT_ORDERS_PATH = (
    ROOT
    / "journal_results"
    / "e5-official-v12-b2-medium700-1000ep-v1"
    / "orders.json"
)


@dataclass(frozen=True)
class ScanJob:
    job_id: str
    qos_budget_s: float
    level: str
    output: Path
    command: tuple[str, ...]
    schedule: QoSScanSchedule


def _replace(command, flag, value):
    result = list(command)
    try:
        index = result.index(flag)
    except ValueError as exc:
        raise ValueError(f"command is missing {flag}") from exc
    result[index + 1] = str(value)
    return result


def build_jobs(
    *,
    orders,
    output_root,
    python=sys.executable,
    device="cpu",
    qos_budgets=QOS_BUDGETS_S,
    levels=LEVELS,
    episodes=EPISODES,
    eval_interval=EVAL_INTERVAL,
):
    pipeline = next(item for item in PIPELINES if item.pipeline_id == "drm_ho")
    output_root = Path(output_root)
    jobs = []
    for qos_budget_s in qos_budgets:
        schedule = schedule_for_qos(qos_budget_s)
        qos_tag = f"qos{schedule.qos_budget_s:g}"
        base = output_root / qos_tag / pipeline.pipeline_id
        for level in levels:
            order = [int(node) for node in orders["drm_ho"][level]["order"]]
            output = base / "baseline" / level / "td3_bc"
            command = build_command(
                pipeline=pipeline,
                level=level,
                order=order,
                output=output,
                base=base,
                python=python,
                device=device,
            )
            command = _replace(command, "--episodes", episodes)
            command = _replace(command, "--eval_interval", eval_interval)
            command = _replace(
                command,
                "--outage_max_s",
                schedule.qos_budget_s,
            )
            command = _replace(
                command,
                "--outage_risk_weight",
                f"{schedule.outage_risk_weight:g}",
            )
            command.extend(
                [
                    "--allow_qos_budget_override",
                    "--qos_violation_penalty",
                    f"{schedule.qos_violation_penalty:g}",
                    "--feasible_completion_reward",
                    f"{schedule.feasible_completion_reward:g}",
                    "--infeasible_completion_penalty",
                    f"{schedule.infeasible_completion_penalty:g}",
                    "--boundary_heading_projection",
                    "--boundary_guard_margin_m",
                    "0.0",
                    "--progress_speed_weight",
                    "1.0",
                ]
            )
            jobs.append(
                ScanJob(
                    job_id=f"{qos_tag}/{level}",
                    qos_budget_s=schedule.qos_budget_s,
                    level=level,
                    output=output,
                    command=tuple(command),
                    schedule=schedule,
                )
            )
    return jobs


def execute(job: ScanJob) -> dict:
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
    with log_path.open("a", encoding="utf-8") as log:
        process = subprocess.run(
            job.command,
            cwd=ROOT,
            stdout=log,
            stderr=subprocess.STDOUT,
            text=True,
            env=env,
        )
    result = {
        "job_id": job.job_id,
        "qos_budget_s": job.qos_budget_s,
        "level": job.level,
        "returncode": process.returncode,
        "elapsed_s": time.time() - started,
        "output": str(job.output),
        "schedule": asdict(job.schedule),
    }
    eval_path = job.output / "eval_history.json"
    if eval_path.is_file():
        payload = json.loads(eval_path.read_text(encoding="utf-8"))
        best = payload.get("eval_best") or {}
        result.update(
            {
                "eval_best_episode": best.get("episode"),
                "eval_best_success": best.get("success"),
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
            }
        )
    return result


def _write_summary(
    results,
    output_root,
    *,
    episodes,
    eval_interval,
    qos_budgets,
):
    output_root.mkdir(parents=True, exist_ok=True)
    payload = {
        "schema": "drm-qos-scan-v1",
        "episodes": int(episodes),
        "evaluation_interval": int(eval_interval),
        "qos_budgets_s": list(qos_budgets),
        "results": results,
    }
    (output_root / "scan_summary.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    fields = (
        "job_id",
        "qos_budget_s",
        "level",
        "returncode",
        "elapsed_s",
        "eval_best_episode",
        "eval_best_success",
        "eval_best_mission_complete",
        "eval_best_qos_feasible",
        "eval_best_visited",
        "eval_best_uploaded_mb",
        "eval_best_task_time_s",
        "eval_best_transmission_delay_s",
        "eval_best_max_contiguous_outage_s",
        "output",
    )
    with (output_root / "scan_summary.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for result in results:
            writer.writerow({key: result.get(key) for key in fields})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--orders", type=Path, default=DEFAULT_ORDERS_PATH)
    parser.add_argument("--parallel", type=int, default=15)
    parser.add_argument(
        "--qos-budget",
        action="append",
        type=float,
        help="run only selected positive QoS budgets; repeat to select several",
    )
    parser.add_argument("--episodes", type=int, default=EPISODES)
    parser.add_argument("--eval-interval", type=int, default=EVAL_INTERVAL)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    if args.parallel <= 0:
        raise ValueError("parallel must be positive")
    if args.episodes <= 0 or args.eval_interval <= 0:
        raise ValueError("episodes and eval interval must be positive")
    qos_budgets = tuple(args.qos_budget or QOS_BUDGETS_S)
    orders = json.loads(args.orders.read_text(encoding="utf-8"))["orders"]
    jobs = build_jobs(
        orders=orders,
        output_root=args.output_root,
        python=args.python,
        device=args.device,
        qos_budgets=qos_budgets,
        episodes=args.episodes,
        eval_interval=args.eval_interval,
    )
    manifest = {
        "schema": "drm-qos-scan-manifest-v1",
        "episodes": args.episodes,
        "evaluation_interval": args.eval_interval,
        "qos_budgets_s": list(qos_budgets),
        "jobs": [
            {
                **asdict(job),
                "output": str(job.output),
                "command": list(job.command),
                "schedule": asdict(job.schedule),
            }
            for job in jobs
        ],
    }
    output_root = args.output_root.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "scan_manifest.json").write_text(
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
    if partial:
        raise RuntimeError(
            "QoS scan outputs already contain files: " + ", ".join(partial)
        )
    results = []
    with concurrent.futures.ThreadPoolExecutor(
        max_workers=args.parallel
    ) as executor:
        futures = {executor.submit(execute, job): job for job in jobs}
        for future in concurrent.futures.as_completed(futures):
            result = future.result()
            results.append(result)
            _write_summary(
                results,
                output_root,
                episodes=args.episodes,
                eval_interval=args.eval_interval,
                qos_budgets=qos_budgets,
            )
            print(
                json.dumps(
                    {
                        "job_id": result["job_id"],
                        "returncode": result["returncode"],
                        "eval_best_qos_feasible": result.get(
                            "eval_best_qos_feasible"
                        ),
                    }
                ),
                flush=True,
            )
    _write_summary(
        results,
        output_root,
        episodes=args.episodes,
        eval_interval=args.eval_interval,
        qos_budgets=qos_budgets,
    )
    raise SystemExit(
        0 if all(result["returncode"] == 0 for result in results) else 1
    )


if __name__ == "__main__":
    main()
