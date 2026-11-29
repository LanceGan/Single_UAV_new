"""Closed-loop E2 rerun with the retained shared actor and assistance logic."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
from pathlib import Path

from evaluation_protocol import (
    DEFAULT_BANDWIDTH_MHZ,
    DEFAULT_EVAL_DELTA_T_S,
    DEFAULT_POLICY_INTERVAL_S,
)
from run_v5_order_replay import _replay_task


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / "P3" / "figs" / "v5" / "source_data" / "e2_trajectory_panels_v5.json"
DEFAULT_OUTPUT = ROOT / "journal_results" / "v5-dt01-b20-eval" / "E2_closed_loop"
METHOD_ALLOWLIST = {
    "Yang-style",
    "EEGA-style GA",
    "SA-D3QN (distance-only SA)",
    "EEAP-PSO",
}


def _safe_name(value):
    return (
        str(value)
        .lower()
        .replace(" ", "_")
        .replace("/", "_")
        .replace("-", "_")
        .replace("(", "")
        .replace(")", "")
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--delta-t", type=float, default=DEFAULT_EVAL_DELTA_T_S)
    parser.add_argument(
        "--policy-interval",
        type=float,
        default=DEFAULT_POLICY_INTERVAL_S,
    )
    parser.add_argument("--bandwidth-mhz", type=float, default=DEFAULT_BANDWIDTH_MHZ)
    parser.add_argument("--stall-steps", type=int, default=None)
    parser.add_argument("--stall-seconds", type=float, default=50.0)
    args = parser.parse_args()
    stall_steps = (
        int(args.stall_steps)
        if args.stall_steps is not None
        else int(round(args.stall_seconds / args.policy_interval))
    )
    payload = json.loads(args.source.read_text(encoding="utf-8"))
    total_steps = int(round(2000 * 0.5 / args.delta_t))
    selected = [
        record
        for record in payload["records"]
        if record["method"] in METHOD_ALLOWLIST
    ]
    tasks = [
        (
            record["level"].lower(),
            _safe_name(record["method"]),
            tuple(record["inspection_order"]),
            args.output.resolve(),
            stall_steps,
            float(args.delta_t),
            total_steps,
            float(args.policy_interval),
            float(args.bandwidth_mhz),
        )
        for record in selected
    ]
    if int(args.workers) <= 1:
        results = [_replay_task(task) for task in tasks]
    else:
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=int(args.workers)
        ) as executor:
            results = list(executor.map(_replay_task, tasks))
    by_key = {
        (record["level"].lower(), _safe_name(record["method"])): record
        for record in selected
    }
    for result in results:
        source = by_key[(result["level"], result["method_id"])]
        result["method"] = source["method"]
        result["inspection_order"] = source["inspection_order"]
        result["source_e2_trace"] = source["source_run"]
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.json").write_text(
        json.dumps(
            {
                "protocol": {
                    "delta_t_s": float(args.delta_t),
                    "policy_interval_s": float(args.policy_interval),
                    "bandwidth_mhz": float(args.bandwidth_mhz),
                    "total_steps": total_steps,
                    "stall_threshold_policy_steps": stall_steps,
                    "stall_threshold_s": (
                        stall_steps * float(args.policy_interval)
                    ),
                },
                "records": results,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "records": len(results),
                "output": str(args.output.resolve()),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
