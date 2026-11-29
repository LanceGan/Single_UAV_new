"""Re-evaluate the retained E2 inspection-order trajectories at 0.1 s."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from evaluation_protocol import DEFAULT_BANDWIDTH_MHZ, DEFAULT_EVAL_DELTA_T_S
from run_dt01_trajectory_reevaluation import METHODS, _replay


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT.parent / "P3" / "figs" / "v5" / "source_data" / "e2_trajectory_panels_v5.json"
DEFAULT_OUTPUT = ROOT / "journal_results" / "v5-dt01-b20-eval" / "E2"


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
    parser.add_argument("--delta-t", type=float, default=DEFAULT_EVAL_DELTA_T_S)
    parser.add_argument("--bandwidth-mhz", type=float, default=DEFAULT_BANDWIDTH_MHZ)
    args = parser.parse_args()
    payload = json.loads(args.source.read_text(encoding="utf-8"))
    records = []
    for record in payload["records"]:
        source_dir = Path(record["source_run"])
        trajectory = source_dir / "trajectory.npz"
        metrics = source_dir / "metrics.json"
        if not trajectory.is_file() or not metrics.is_file():
            raise FileNotFoundError(
                f"missing E2 trace for {record['method']} {record['level']}"
            )
        method_id = (
            f"e2_{_safe_name(record['method'])}_{record['level'].lower()}"
        )
        METHODS[method_id] = {
            "source": source_dir,
            "display": f"E2 {record['method']}",
            "variant": (
                "baseline"
                if record["control"] == "Full MapGuide restart"
                else "A"
            ),
            "trajectory_path": trajectory,
            "metrics_path": metrics,
            "inspection_order": record["inspection_order"],
            "total_steps": 2000,
        }
        report = _replay(
            record["level"].lower(),
            method_id,
            delta_t=args.delta_t,
            bandwidth_mhz=args.bandwidth_mhz,
            output=args.output.resolve() / _safe_name(record["method"]),
        )
        report.update(
            {
                "method_id": method_id,
                "control": record["control"],
                "source_run": record["source_run"],
            }
        )
        records.append(report)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "summary.json").write_text(
        json.dumps(
            {
                "protocol": {
                    "delta_t_s": float(args.delta_t),
                    "bandwidth_mhz": float(args.bandwidth_mhz),
                    "policy_interval_s": 0.5,
                    "metric_scope": (
                        "retained E2 trajectory resampled at 0.1 s with upload "
                        "and outage accounting rerun"
                    ),
                },
                "records": records,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "records": len(records),
                "complete": sum(item["mission_complete"] for item in records),
                "feasible": sum(item["qos_feasible"] for item in records),
                "output": str(args.output.resolve()),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
