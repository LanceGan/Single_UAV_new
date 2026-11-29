"""Aggregate all 0.1 s re-evaluation artifacts with explicit metric scope."""

from __future__ import annotations

import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
BASE = ROOT / "journal_results" / "v5-dt01-b20-eval"
DETERMINISTIC_BASE = BASE / "trajectory_replay"


def _read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _record_from_metrics(path, *, experiment, scope):
    metrics = _read(path)
    complete = bool(metrics["mission_complete"])
    return {
        "experiment": experiment,
        "method": metrics.get("method") or metrics.get("algorithm"),
        "level": str(metrics["level"]).capitalize(),
        "task_time_s": metrics.get("task_time_s"),
        "transmission_delay_s": metrics.get("transmission_delay_s"),
        "objective_s": (
            metrics["task_time_s"] + metrics["transmission_delay_s"]
            if complete
            else None
        ),
        "contiguous_outage_s": metrics.get("outage_time_s"),
        "visited_points": metrics.get("visited_inspection_points"),
        "uploaded_mb": metrics.get("uploaded_mb"),
        "complete": complete,
        "feasible": bool(metrics.get("qos_feasible")),
        "termination_reason": metrics.get("termination_reason"),
        "mission_horizon_s": metrics.get("mission_horizon_s"),
        "evaluation_delta_t_s": metrics.get("evaluation_delta_t_s"),
        "policy_interval_s": metrics.get("policy_interval_s"),
        "bandwidth_mhz": metrics.get("bandwidth_mhz"),
        "metric_scope": scope,
        "source_metrics": str(Path(path).resolve()),
    }


def _actor_manifest():
    records = []
    for path in sorted((BASE / "actor_manifest").glob("*/*/*/metrics.json")):
        metrics = _read(path)
        records.append(
            _record_from_metrics(
                path,
                experiment=metrics["experiment_group"],
                scope="closed-loop eval-best actor",
            )
        )
    return records


def _e5_actor():
    records = []
    summary = _read(BASE / "E5_actor_only" / "summary.json")
    for item in summary["records"]:
        metrics = _read(item["metrics_path"])
        records.append(
            _record_from_metrics(
                item["metrics_path"],
                experiment="E5",
                scope="closed-loop eval-best actor",
            )
        )
    return records


def _e5_communication():
    summary = _read(BASE / "communication_tsp_ca_td3" / "summary.json")
    records = []
    for item in summary["records"]:
        report = item["report"]
        path = (
            BASE
            / "communication_tsp_ca_td3"
            / item["method_id"]
            / item["level"]
            / "metrics.json"
        )
        complete = bool(report["mission_complete"])
        records.append(
            {
                "experiment": "E5",
                "method": "Communication-oriented TSP+CA-TD3",
                "level": item["level"].capitalize(),
                "task_time_s": report.get("task_time_s"),
                "transmission_delay_s": report.get("transmission_delay_s"),
                "objective_s": (
                    report.get("task_time_s", 0.0)
                    + report.get("transmission_delay_s", 0.0)
                    if complete
                    else None
                ),
                "contiguous_outage_s": report.get("outage_time_s"),
                "visited_points": report.get("visited_inspection_points"),
                "uploaded_mb": report.get("uploaded_mb"),
                "complete": complete,
                "feasible": bool(report.get("qos_feasible")),
                "termination_reason": report.get("termination_reason"),
                "mission_horizon_s": 1000.0,
                "evaluation_delta_t_s": report.get("evaluation_delta_t_s", 0.1),
                "policy_interval_s": report.get("policy_interval_s", 0.5),
                "bandwidth_mhz": report.get("bandwidth_mhz", 20.0),
                "metric_scope": "closed-loop actor + MapGuide assistance",
                "source_metrics": str(path.resolve()),
            }
        )
    return records


def _trajectory_replays():
    wanted = {
        DETERMINISTIC_BASE / "mco-astar",
        DETERMINISTIC_BASE / "dual-map-astar",
        DETERMINISTIC_BASE / "e4-low-qos5",
    }
    records = []
    for root in wanted:
        for path in sorted(root.glob("*/metrics.json")):
            if "qos5" in str(path) and "/low/" not in str(path):
                continue
            metrics = _read(path)
            experiment = "E1" if "dual-map" in str(path) else "E5"
            if "qos5" in str(path):
                experiment = "E4"
                metrics["method"] = "E4 QoS 5"
            scope = (
                "fixed retained trajectory resampled at 0.1 s"
                if "qos5" in str(path)
                else "deterministic planner rerun at B=20 MHz and resampled to 0.1 s"
            )
            records.append(
                _record_from_metrics(
                    path,
                    experiment=experiment,
                    scope=scope,
                )
            )
    return records


def _e2_closed_loop():
    summary = _read(BASE / "E2_closed_loop" / "summary.json")
    records = []
    for item in summary["records"]:
        report = item["report"]
        complete = bool(report["mission_complete"])
        path = (
            BASE
            / "E2_closed_loop"
            / item["method_id"]
            / item["level"]
            / "metrics.json"
        )
        records.append(
            {
                "experiment": "E2",
                "method": item["method"],
                "level": item["level"].capitalize(),
                "task_time_s": report.get("task_time_s"),
                "transmission_delay_s": report.get("transmission_delay_s"),
                "objective_s": (
                    report.get("task_time_s", 0.0)
                    + report.get("transmission_delay_s", 0.0)
                    if complete
                    else None
                ),
                "contiguous_outage_s": report.get("outage_time_s"),
                "visited_points": report.get("visited_inspection_points"),
                "uploaded_mb": report.get("uploaded_mb"),
                "complete": complete,
                "feasible": bool(report.get("qos_feasible")),
                "termination_reason": report.get("termination_reason"),
                "mission_horizon_s": 1000.0,
                "evaluation_delta_t_s": report.get("evaluation_delta_t_s", 0.1),
                "policy_interval_s": report.get("policy_interval_s", 0.5),
                "bandwidth_mhz": report.get("bandwidth_mhz", 20.0),
                "metric_scope": "closed-loop actor + MapGuide assistance",
                "source_metrics": str(path.resolve()),
            }
        )
    actor_records = _actor_manifest()
    proposed = [
        record
        for record in actor_records
        if record["experiment"] == "E1" and record["method"] == "E1 CA-TD3"
    ]
    for record in proposed:
        records.append(
            {
                **record,
                "experiment": "E2",
                "method": "Proposed PRIGA",
                "metric_scope": "closed-loop eval-best actor",
            }
        )
    distance = [
        record
        for record in _e5_actor()
        if record["method"] == "Distance-TSP+TD3"
    ]
    for record in distance:
        records.append(
            {
                **record,
                "experiment": "E2",
                "method": "Distance-TSP+CA-TD3",
                "metric_scope": "closed-loop eval-best actor",
            }
        )
    return records


def main():
    global BASE
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    args = parser.parse_args()
    BASE = args.base.resolve()
    BASE.mkdir(parents=True, exist_ok=True)
    records = [
        *_actor_manifest(),
        *_e2_closed_loop(),
        *_e5_actor(),
        *_e5_communication(),
        *_trajectory_replays(),
    ]
    aggregate = {
        "protocol": {
            "delta_t_s": 0.1,
            "policy_interval_s": 0.5,
            "action_repeat_slots": 5,
            "bandwidth_mhz": 20.0,
            "data_rate_unit": "MB/s",
            "horizon_rule": "all source physical horizons are preserved by a 5x step count",
            "scope_warning": (
                "Rows with fixed-trajectory replay reuse a trajectory generated "
                "under 0.5 s; they are not closed-loop retraining results."
            ),
        },
        "records": sorted(
            records,
            key=lambda item: (
                item["experiment"],
                item["method"],
                item["level"],
                item["metric_scope"],
            ),
        ),
    }
    (BASE / "summary.json").write_text(
        json.dumps(aggregate, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    columns = [
        "experiment",
        "method",
        "level",
        "task_time_s",
        "transmission_delay_s",
        "objective_s",
        "contiguous_outage_s",
        "visited_points",
        "uploaded_mb",
        "complete",
        "feasible",
        "termination_reason",
        "mission_horizon_s",
        "evaluation_delta_t_s",
        "policy_interval_s",
        "bandwidth_mhz",
        "metric_scope",
        "source_metrics",
    ]
    with (BASE / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        for record in aggregate["records"]:
            writer.writerow({key: record.get(key) for key in columns})

    def table(experiment):
        selected = [
            record
            for record in aggregate["records"]
            if record["experiment"] == experiment
        ]
        lines = [
            "| Method | Profile | Complete | Feasible | T (s) | tau (s) | J (s) | Outage (s) | Visits | Upload (MB) | Scope |",
            "|---|---:|:---:|:---:|---:|---:|---:|---:|---:|---:|---|",
        ]
        for record in selected:
            def fmt(value, digits=1):
                return "-" if value is None else f"{float(value):.{digits}f}"

            lines.append(
                "| "
                + " | ".join(
                    [
                        record["method"],
                        record["level"],
                        "yes" if record["complete"] else "no",
                        "yes" if record["feasible"] else "no",
                        fmt(record["task_time_s"]),
                        fmt(record["transmission_delay_s"]),
                        fmt(record["objective_s"]),
                        fmt(record["contiguous_outage_s"]),
                        str(record["visited_points"]),
                        fmt(record["uploaded_mb"]),
                        record["metric_scope"],
                    ]
                )
                + " |"
            )
        return "\n".join(lines)

    policy_intervals = sorted(
        {float(record["policy_interval_s"]) for record in records}
    )
    policy_text = ", ".join(f"{value:g} s" for value in policy_intervals)
    report = f"""# V5 0.1 s re-evaluation

Protocol: `Delta t = 0.1 s`, policy interval {policy_text}, unchanged physical
mission horizon, `B = 20 MHz`, and data rate in `MB/s`. The 84-row
machine-readable table is in `summary.csv`; detailed trajectories and per-run
metrics are under this directory.

## E5 complete pipelines

{table("E5")}

## E2 inspection-order comparison

{table("E2")}

## E3 A2G observability ablation

{table("E3")}
"""
    (BASE / "report.md").write_text(report, encoding="utf-8")
    print(
        json.dumps(
            {
                "records": len(records),
                "complete": sum(record["complete"] for record in records),
                "feasible": sum(record["feasible"] for record in records),
                "summary_json": str((BASE / "summary.json").resolve()),
                "summary_csv": str((BASE / "summary.csv").resolve()),
                "report_md": str((BASE / "report.md").resolve()),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
