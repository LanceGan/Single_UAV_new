#!/usr/bin/env python3
"""Replay one CA-TD3 executor on the final inspection-order alternatives."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from run_e1_fixed_priga import ActorRun, evaluate_actor
from run_e1_fixed_priga_v13 import actor_runs
from simulation_protocol import PROTOCOL


ROOT = Path(__file__).resolve().parent
E5_ROOT = ROOT / "journal_results" / "e5-final-v13-all-results-v1"
OUTPUT_ROOT = (
    ROOT / "journal_results" / "e2-ca-td3-inspection-orders-v1"
)
LEVELS = ("low", "medium", "high")
ORDER_SOURCES = (
    ("priga", "PRIGA", "drm_ho"),
    ("eega_td3_order", "EEGA-TD3", "eega_td3"),
    ("sa_d3qn_order", "SA-D3QN", "sa_d3qn"),
    ("capud_order", "CAPUD (G2A-aware TSP)", "capud_g2a_tsp_ppo"),
    ("mco_astar_order", "MCO-A*", "mco_astar_eeap_pso"),
)


def _ca_td3_runs() -> dict[str, ActorRun]:
    return {
        run.level: run
        for run in actor_runs()
        if run.method == "ca_td3" and run.level in LEVELS
    }


def _inspection_order(method_id: str, level: str) -> list[int]:
    config = json.loads(
        (E5_ROOT / method_id / level / "run_config.json").read_text(
            encoding="utf-8"
        )
    )
    order = [int(value) for value in config["order"]]
    if sorted(order) != list(range(1, 9)):
        raise ValueError(
            f"{method_id}/{level} does not define an eight-point order"
        )
    return order


def _summary_row(
    method_id: str,
    method: str,
    level: str,
    order: list[int],
    report: dict,
    metrics_path: Path,
    trajectory_path: Path,
) -> dict:
    mission_complete = bool(report.get("mission_complete", False))
    task_time_s = float(report.get("task_time_s", 0.0))
    transmission_delay_s = float(
        report.get("transmission_delay_s", 0.0)
    )
    return {
        "method_id": method_id,
        "method": method,
        "level": level,
        "inspection_order": order,
        "mission_complete": mission_complete,
        "qos_feasible": bool(report.get("qos_feasible", False)),
        "visited_inspection_points": int(
            report.get("visited_inspection_points", 0)
        ),
        "uploaded_mb": float(report.get("uploaded_mb", 0.0)),
        "task_time_s": task_time_s,
        "transmission_delay_s": transmission_delay_s,
        "objective_s": (
            task_time_s + transmission_delay_s
            if mission_complete
            else None
        ),
        "max_contiguous_outage_s": float(
            report.get(
                "outage_time_s",
                report.get("max_continuous_outage_s", 0.0),
            )
        ),
        "mean_uplink_rate_mb_s": float(
            report.get("mean_uplink_rate_mb_s", 0.0)
        ),
        "termination_reason": str(report.get("termination_reason", "")),
        "metrics_path": str(metrics_path.resolve()),
        "trajectory_path": str(trajectory_path.resolve()),
    }


def running_rows() -> list[dict]:
    runs = _ca_td3_runs()
    rows = []
    for method_id, method, source_method in ORDER_SOURCES:
        for level in LEVELS:
            order = _inspection_order(source_method, level)
            order_root = OUTPUT_ROOT / "orders" / method_id
            evaluate_actor(
                runs[level],
                order_root,
                order=tuple(order),
            )
            metrics_path = (
                order_root / "runs" / "ca_td3" / level / "metrics.json"
            )
            trajectory_path = (
                order_root / "runs" / "ca_td3" / level / "trajectory.npz"
            )
            report = json.loads(metrics_path.read_text(encoding="utf-8"))
            rows.append(
                _summary_row(
                    method_id,
                    method,
                    level,
                    order,
                    report,
                    metrics_path,
                    trajectory_path,
                )
            )
            print(f"completed {method}/{level}", flush=True)
    return rows


def main() -> None:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    rows = running_rows()
    payload = {
        "schema_version": 1,
        "protocol_version": PROTOCOL.version,
        "selection": (
            "The same per-level DRM-HO CA-TD3 eval-best actor is replayed "
            "without additional training on every final inspection order."
        ),
        "order_sources": {
            method_id: source_method
            for method_id, _, source_method in ORDER_SOURCES
        },
        "metric_definitions": {
            "objective_s": "task_time_s + transmission_delay_s",
            "max_contiguous_outage_s": (
                "maximum contiguous G2A outage in the deterministic replay"
            ),
            "mean_uplink_rate_mb_s": (
                "arithmetic mean of data_rate_mb_s over all 0.1 s samples"
            ),
        },
        "records": rows,
    }
    (OUTPUT_ROOT / "summary.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    fields = [
        "method",
        "level",
        "inspection_order",
        "mission_complete",
        "qos_feasible",
        "visited_inspection_points",
        "uploaded_mb",
        "task_time_s",
        "transmission_delay_s",
        "objective_s",
        "max_contiguous_outage_s",
        "mean_uplink_rate_mb_s",
        "termination_reason",
    ]
    with (OUTPUT_ROOT / "summary.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for record in rows:
            row = {key: record[key] for key in fields}
            row["inspection_order"] = " -> ".join(
                str(value) for value in record["inspection_order"]
            )
            writer.writerow(row)
    print(OUTPUT_ROOT / "summary.json")
    print(OUTPUT_ROOT / "summary.csv")


if __name__ == "__main__":
    main()
