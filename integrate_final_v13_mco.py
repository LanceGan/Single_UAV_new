#!/usr/bin/env python3
"""Attach the final-protocol MCO run to the v13 result bundle."""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
BUNDLE = ROOT / "journal_results" / "e5-final-v13-all-results-v1"
MCO_ROOT = BUNDLE / "mco_astar_eeap_pso"
SUMMARY = BUNDLE / "summary.json"
METHOD_ID = "mco_astar_eeap_pso"
METHOD_NAME = "MCO-A* + EEAP-PSO"
LEVELS = ("low", "medium", "high")


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> None:
    summary = _load(SUMMARY)
    retained = [
        record
        for record in summary["records"]
        if record.get("method_id") != METHOD_ID
    ]
    new_records = []
    for level in LEVELS:
        run_dir = MCO_ROOT / level
        metrics = _load(run_dir / "metrics.json")
        trajectory = run_dir / "trajectory.npz"
        if not trajectory.is_file():
            raise FileNotFoundError(trajectory)
        new_records.append(
            {
                "method_id": METHOD_ID,
                "method": METHOD_NAME,
                "level": level,
                "eval_best_episode": 0,
                "mission_complete": bool(metrics["mission_complete"]),
                "qos_feasible": bool(metrics["qos_feasible"]),
                "visited_inspection_points": int(
                    metrics["visited_inspection_points"]
                ),
                "uploaded_mb": float(metrics["uploaded_mb"]),
                "task_time_s": float(metrics["task_time_s"]),
                "transmission_delay_s": float(
                    metrics["transmission_delay_s"]
                ),
                "cmax_s": float(metrics["max_continuous_outage_s"]),
                "boundary_violations": int(
                    metrics.get("boundary_clips", 0)
                ),
                "actor_sha256": None,
                "trajectory_available": True,
            }
        )
    summary["records"] = retained + new_records
    summary["selection_rule"] = (
        "eval_best for learning methods; deterministic final-protocol "
        "MCO-A* + EEAP-PSO replay"
    )
    SUMMARY.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "summary": str(SUMMARY.resolve()),
                "added_records": len(new_records),
                "methods": sorted(
                    {record["method_id"] for record in summary["records"]}
                ),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
