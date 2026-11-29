"""Evaluate a normalized actor manifest on the 0.1 s physical-time grid."""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import io
import json
from pathlib import Path

import numpy as np

from evaluate_d3qn import evaluate_checkpoint as evaluate_d3qn
from evaluate_policy import evaluate_checkpoint as evaluate_continuous
from evaluation_protocol import (
    DEFAULT_BANDWIDTH_MHZ,
    DEFAULT_EVAL_DELTA_T_S,
    DEFAULT_POLICY_INTERVAL_S,
)
from run_dt01_e5_actor_reevaluation import _context_for, _safe_name


ROOT = Path(__file__).resolve().parent
DEFAULT_MANIFEST = (
    ROOT
    / "journal_results"
    / "v5-dt01-b20-eval"
    / "manifests"
    / "paper_actor_records.json"
)
DEFAULT_OUTPUT = ROOT / "journal_results" / "v5-dt01-b20-eval" / "actor_manifest"


def _read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _run_task(task):
    record, output_root, protocol = task
    actor = Path(record["actor"])
    if not actor.is_file():
        raise FileNotFoundError(actor)
    context = _context_for(
        record,
        record["level"].lower(),
        delta_t=protocol["delta_t_s"],
        policy_interval_s=protocol["policy_interval_s"],
        bandwidth_mhz=protocol["bandwidth_mhz"],
    )
    evaluator = evaluate_d3qn if context.algorithm == "d3qn" else evaluate_continuous
    with contextlib.redirect_stdout(io.StringIO()):
        report, trace = evaluator(context, actor)
    report.update(
        {
            "experiment_group": record["group"],
            "method": record["method"],
            "level": record["level"],
            "actor": str(actor.resolve()),
            "outage_limit_s": context.outage_max_s,
            "weight_w1": record.get("w1"),
            "weight_w2": record.get("w2"),
            "metric_scope": (
                "retained eval-best actor under the unchanged physical horizon; "
                "0.1 s integration and outage classification, 0.5 s held policy "
                "command, 20 MHz bandwidth, MB/s payload rate"
            ),
        }
    )
    target = Path(output_root) / _safe_name(record["group"]) / _safe_name(record["method"])
    target = target / record["level"].lower()
    target.mkdir(parents=True, exist_ok=True)
    (target / "metrics.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    np.savez(target / "trajectory.npz", **trace)
    return {
        "group": record["group"],
        "method": record["method"],
        "level": record["level"],
        "complete": report["mission_complete"],
        "feasible": report["qos_feasible"],
        "task_time_s": report["task_time_s"],
        "transmission_delay_s": report["transmission_delay_s"],
        "objective_s": (
            report["task_time_s"] + report["transmission_delay_s"]
            if report["mission_complete"]
            else None
        ),
        "contiguous_outage_s": report["outage_time_s"],
        "visited_points": report["visited_inspection_points"],
        "uploaded_mb": report["uploaded_mb"],
        "termination_reason": report["termination_reason"],
        "outage_limit_s": context.outage_max_s,
        "w1": record.get("w1"),
        "w2": record.get("w2"),
        "metrics_path": str(target / "metrics.json"),
        "trajectory_path": str(target / "trajectory.npz"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--groups", nargs="+", default=None)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--delta-t", type=float, default=DEFAULT_EVAL_DELTA_T_S)
    parser.add_argument(
        "--policy-interval",
        type=float,
        default=DEFAULT_POLICY_INTERVAL_S,
    )
    parser.add_argument("--bandwidth-mhz", type=float, default=DEFAULT_BANDWIDTH_MHZ)
    args = parser.parse_args()
    payload = _read_json(args.manifest)
    protocol = {
        "delta_t_s": float(args.delta_t),
        "policy_interval_s": float(args.policy_interval),
        "bandwidth_mhz": float(args.bandwidth_mhz),
        "data_rate_unit": "MB/s",
        "time_horizon_rule": "source total_steps multiplied by 0.5/delta_t",
        "policy_rule": "one held actor command per 0.5 s",
    }
    selected_groups = set(args.groups) if args.groups else None
    records = [
        record
        for record in payload["records"]
        if record.get("actor")
        and (selected_groups is None or record["group"] in selected_groups)
    ]
    tasks = [(record, args.output.resolve(), protocol) for record in records]
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "protocol.json").write_text(
        json.dumps(
            {
                **protocol,
                "manifest": str(args.manifest.resolve()),
                "groups": sorted({record["group"] for record in records}),
                "tasks": len(tasks),
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    if int(args.workers) <= 1:
        results = [_run_task(task) for task in tasks]
    else:
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=int(args.workers)
        ) as executor:
            results = list(executor.map(_run_task, tasks))
    summary = {
        "protocol": protocol,
        "records": sorted(
            results,
            key=lambda item: (
                item["group"],
                item["method"],
                item["level"],
            ),
        ),
    }
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "records": len(results),
                "complete": sum(item["complete"] for item in results),
                "feasible": sum(item["feasible"] for item in results),
                "output": str(args.output.resolve()),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
