#!/usr/bin/env python3
"""Replay final v13 eval-best actors on the fixed PRIGA order."""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
from pathlib import Path

from run_e1_fixed_priga import (
    ActorRun,
    DISPLAY,
    LEVELS,
    METHODS,
    PRIGA_ORDER,
    _blank_mco_row,
    _summary_row,
    evaluate_actor,
)
from simulation_protocol import PROTOCOL


ROOT = Path(__file__).resolve().parent
V13_ROOT = ROOT / "journal_results" / "e5-final-v13-all-results-v1"
DEFAULT_OUTPUT = ROOT / "journal_results" / "e1-fixed-priga-v13-results-v1"


def _actor_path(method: str, level: str) -> Path:
    root = V13_ROOT / method / level
    pth = root / "actor_eval_best.pth"
    pt = root / "actor_eval_best.pt"
    if pth.is_file():
        return pth
    if pt.is_file():
        return pt
    raise FileNotFoundError(f"no eval-best actor for {method}/{level}")


def actor_runs() -> list[ActorRun]:
    runs = []
    entries = (
        ("ca_td3", "drm_ho"),
        ("eega_td3", "eega_td3"),
        ("capud_ppo", "capud_g2a_tsp_ppo"),
        ("sa_d3qn", "sa_d3qn"),
    )
    for component, source_method in entries:
        for level in LEVELS:
            root = V13_ROOT / source_method / level
            runs.append(
                ActorRun(
                    component,
                    level,
                    _actor_path(source_method, level),
                    root / "run_config.json",
                    root / "eval_history.json",
                    (
                        f"final v13 {DISPLAY[component]} eval-best actor; "
                        f"source={source_method}/{level}"
                    ),
                )
            )
    return runs


def _evaluate(
    run: ActorRun,
    output_root: str,
) -> dict:
    return evaluate_actor(run, Path(output_root))


def _unavailable_row(
    method: str,
    level: str,
    reason: str,
) -> dict:
    row = _blank_mco_row(level)
    row.update(
        {
            "method_id": method,
            "method": DISPLAY[method],
            "termination_reason": reason,
        }
    )
    return row


def _mco_row(output_root: Path, level: str) -> dict:
    target = output_root / "runs" / "mco_astar" / level
    metrics_path = target / "metrics.json"
    if not metrics_path.is_file():
        return _blank_mco_row(level)
    report = json.loads(metrics_path.read_text(encoding="utf-8"))
    report.update(
        {
            "component_method": DISPLAY["mco_astar"],
            "component_method_id": "mco_astar",
            "replay_level": level,
            "fixed_inspection_order": list(PRIGA_ORDER),
        }
    )
    metrics_path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return _summary_row(report, "mco_astar", level, target)


def _write_manifest(
    rows: list[dict],
    output_root: Path,
    max_workers: int,
) -> None:
    rows = sorted(
        rows,
        key=lambda row: (
            METHODS.index(row["method_id"]),
            LEVELS.index(row["level"]),
        ),
    )
    payload = {
        "schema_version": 1,
        "protocol_version": PROTOCOL.version,
        "fixed_inspection_order": list(PRIGA_ORDER),
        "source_bundle": str(V13_ROOT.resolve()),
        "selection": (
            "Final v13 eval-best actors are replayed without further training "
            "on the common PRIGA inspection order."
        ),
        "parallel_workers": max_workers,
        "unavailable": {
            f"{row['method_id']}/{row['level']}": row[
                "termination_reason"
            ]
            for row in rows
            if not row.get("trajectory_path")
        },
        "metric_definitions": {
            "flight_distance_m": (
                "sum of consecutive trajectory-segment lengths"
            ),
            "average_speed_mps": "flight_distance_m / task_time_s",
            "mean_uplink_rate_mb_s": (
                "arithmetic mean over all equal-duration trajectory samples"
            ),
            "max_contiguous_outage_s": (
                "maximum contiguous G2A outage duration in the replay"
            ),
            "qos_feasible": (
                "mission complete and max contiguous outage <= the common "
                "5 s budget"
            ),
        },
        "records": rows,
    }
    (output_root / "summary.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    with (output_root / "summary.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            output = dict(row)
            output["inspection_order"] = " -> ".join(
                str(value) for value in PRIGA_ORDER
            )
            writer.writerow(output)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    output_root = args.output.resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    runs = actor_runs()
    missing = [
        str(path)
        for run in runs
        for path in (run.actor, run.source_config, run.source_history)
        if not path.is_file()
    ]
    if missing:
        raise FileNotFoundError("\n".join(missing))

    rows = []
    if args.workers <= 1:
        rows = [_evaluate(run, str(output_root)) for run in runs]
    else:
        with concurrent.futures.ProcessPoolExecutor(
            max_workers=args.workers
        ) as executor:
            future_by_run = {
                executor.submit(_evaluate, run, str(output_root)): run
                for run in runs
            }
            for future in concurrent.futures.as_completed(future_by_run):
                run = future_by_run[future]
                try:
                    rows.append(future.result())
                    print(f"completed {run.method}/{run.level}", flush=True)
                except Exception as error:
                    rows.append(
                        _unavailable_row(
                            run.method,
                            run.level,
                            f"replay_failure:{type(error).__name__}",
                        )
                    )
                    print(
                        f"failed {run.method}/{run.level}: "
                        f"{type(error).__name__}: {error}",
                        flush=True,
                    )

    rows.extend(_mco_row(output_root, level) for level in LEVELS)
    _write_manifest(rows, output_root, args.workers)
    print(output_root / "summary.json")
    print(output_root / "summary.csv")


if __name__ == "__main__":
    main()
