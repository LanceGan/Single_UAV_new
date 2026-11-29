"""Re-evaluate the communication-oriented TSP complete pipeline."""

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
ORDER = (1, 6, 5, 2, 3, 4)
DEFAULT_OUTPUT = (
    ROOT / "journal_results" / "v5-dt01-b20-eval" / "communication_tsp_ca_td3"
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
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
    total_steps = int(round(2000 * 0.5 / args.delta_t))
    tasks = [
        (
            level,
            "communication_tsp",
            ORDER,
            args.output.resolve(),
            stall_steps,
            float(args.delta_t),
            total_steps,
            float(args.policy_interval),
            float(args.bandwidth_mhz),
        )
        for level in ("low", "medium", "high")
    ]
    if int(args.workers) <= 1:
        records = [_replay_task(task) for task in tasks]
    else:
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=int(args.workers)
        ) as executor:
            records = list(executor.map(_replay_task, tasks))
    args.output.mkdir(parents=True, exist_ok=True)
    summary = {
        "protocol": {
            "delta_t_s": float(args.delta_t),
            "policy_interval_s": float(args.policy_interval),
            "bandwidth_mhz": float(args.bandwidth_mhz),
            "total_steps": total_steps,
            "order": list(ORDER),
            "stall_threshold_s": stall_steps * float(args.policy_interval),
            "source": "CA-TD3 actor with the existing MapGuide completion fallback",
        },
        "records": records,
    }
    (args.output / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "records": len(records),
                "output": str(args.output.resolve()),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
