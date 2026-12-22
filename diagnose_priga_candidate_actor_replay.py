#!/usr/bin/env python3
"""Replay retained DRM-HO eval-best actors on PRIGA diagnostic orders.

No network weights are changed or trained.  The three scenarios compare the
current PRIGA order with the alternate order selected by the upload-gap
objective at a scale/hotspot boundary:

1. the representative 700 MB heterogeneous profile;
2. the official Medium proportions scaled by 1.5;
3. the official High profile's best and second-best PRIGA orders.
"""

from __future__ import annotations

import csv
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

import diagnose_priga_objective_candidates as priga
from evaluate_policy import evaluate_checkpoint, load_run_context
from simulation_protocol import PROTOCOL


ROOT = Path(__file__).resolve().parent
SOURCE_ROOT = ROOT / "journal_results" / "e5-final-v13-all-results-v1" / "drm_ho"
OUTPUT_ROOT = priga.OUTPUT_ROOT / "actor_replay"
BEST_ORDER = (1, 8, 6, 5, 3, 2, 7, 4)
ALTERNATE_ORDER = (1, 8, 6, 5, 4, 7, 2, 3)


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _scenarios() -> list[dict]:
    medium = priga._payloads("medium")
    return [
        {
            "name": "representative_medium_700",
            "level": "medium",
            "payloads_mb": priga.REPRESENTATIVE_MEDIUM_700_MB.copy(),
            "alternate_role": "upload_gap_winner",
            "reason": (
                "Fixed-total 700 MB hotspot profile where upload_gap selects "
                "the alternate order while current/shared_time retain PRIGA."
            ),
        },
        {
            "name": "medium_proportions_x1p5",
            "level": "medium",
            "payloads_mb": medium * 1.5,
            "alternate_role": "upload_gap_winner",
            "reason": (
                "Proportional scale control around the upload-gap crossing "
                "for the Medium profile."
            ),
        },
        {
            "name": "representative_high_1000",
            "level": "high",
            "payloads_mb": priga.REPRESENTATIVE_HIGH_1000_MB.copy(),
            "alternate_role": "upload_gap_winner",
            "reason": (
                "Fixed-total 1000 MB profile obtained by a small balanced "
                "hotspot adjustment of the official High vector; upload_gap "
                "selects the alternate order while current/shared_time retain "
                "PRIGA."
            ),
        },
        {
            "name": "official_high_best_vs_second",
            "level": "high",
            "payloads_mb": priga._payloads("high").copy(),
            "alternate_role": "upload_gap_near_tie_runner_up",
            "reason": (
                "Official High profile where the upload-gap objective leaves "
                "the current order ahead of the second-best order by 0.00561."
            ),
        },
    ]


def _context_for(
    level: str,
    payloads_mb: np.ndarray,
    order: tuple[int, ...],
):
    source_dir = SOURCE_ROOT / level
    context = load_run_context(
        source_dir,
        delta_t=PROTOCOL.delta_t_s,
        total_steps=PROTOCOL.horizon_steps,
        policy_interval_s=PROTOCOL.delta_t_s,
        bandwidth_mhz=PROTOCOL.bandwidth_mhz,
    )
    payloads = np.asarray(payloads_mb, dtype=float)
    config = dict(context.config)
    config.update(
        {
            "order": list(order),
            "payloads_mb": payloads.tolist(),
            "max_payload_mb": float(np.max(payloads)),
        }
    )
    return replace(
        context,
        order=order,
        payloads_mb=payloads,
        config=config,
        max_payload_mb=float(np.max(payloads)),
    )


def _trace_mean_rate(trace: dict) -> float:
    rates = np.asarray(trace.get("data_rate_mb_s", []), dtype=float)
    return float(np.mean(rates)) if rates.size else 0.0


def _summary_row(
    scenario: dict,
    variant: str,
    order: tuple[int, ...],
    report: dict,
    trace: dict,
    metrics_path: Path,
    trajectory_path: Path,
) -> dict:
    mission_complete = bool(report.get("mission_complete", False))
    task_time = float(report.get("task_time_s", 0.0))
    delay = float(report.get("transmission_delay_s", 0.0))
    return {
        "scenario": scenario["name"],
        "source_level": scenario["level"],
        "variant": variant,
        "alternate_order_role": report.get("alternate_order_role"),
        "order": list(order),
        "payloads_mb": [float(v) for v in scenario["payloads_mb"]],
        "total_payload_mb": float(
            np.sum(scenario["payloads_mb"])
        ),
        "mission_complete": mission_complete,
        "qos_feasible": bool(report.get("qos_feasible", False)),
        "visited_inspection_points": int(
            report.get("visited_inspection_points", 0)
        ),
        "uploaded_mb": float(report.get("uploaded_mb", 0.0)),
        "task_time_s": task_time,
        "transmission_delay_s": delay,
        "objective_s": task_time + delay if mission_complete else None,
        "max_continuous_outage_s": float(
            report.get("outage_time_s", 0.0)
        ),
        "total_outage_time_s": float(
            report.get("total_outage_time_s", 0.0)
        ),
        "flight_distance_m": float(
            report.get("flight_distance_m", 0.0)
        ),
        "average_speed_mps": float(
            report.get("average_speed_mps", 0.0)
        ),
        "mean_uplink_rate_mb_s": _trace_mean_rate(trace),
        "boundary_violations": int(
            report.get("boundary_violations", 0)
        ),
        "termination_reason": str(
            report.get("termination_reason", "")
        ),
        "metrics_path": str(metrics_path.resolve()),
        "trajectory_path": str(trajectory_path.resolve()),
    }


def _write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def _write_csv(path: Path, rows: list[dict]) -> None:
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            output = dict(row)
            for key, value in output.items():
                if isinstance(value, (list, tuple)):
                    output[key] = " ".join(str(item) for item in value)
            writer.writerow(output)


def main() -> None:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    rows: list[dict] = []
    for scenario in _scenarios():
        for variant, order in (
            ("current_target_order", BEST_ORDER),
            ("alternate_order", ALTERNATE_ORDER),
        ):
            level = scenario["level"]
            checkpoint = SOURCE_ROOT / level / "actor_eval_best.pth"
            context = _context_for(
                level,
                scenario["payloads_mb"],
                order,
            )
            report, trace = evaluate_checkpoint(context, checkpoint)
            target = (
                OUTPUT_ROOT / scenario["name"] / variant
            )
            target.mkdir(parents=True, exist_ok=True)
            report = dict(report)
            report.update(
                {
                    "diagnostic_only": True,
                    "retrained": False,
                    "scenario": scenario["name"],
                    "scenario_reason": scenario["reason"],
                    "variant": variant,
                    "alternate_order_role": (
                        "current_target_winner"
                        if variant == "current_target_order"
                        else scenario["alternate_role"]
                    ),
                    "source_checkpoint": str(checkpoint.resolve()),
                    "source_actor_level": level,
                    "replayed_inspection_order": list(order),
                    "replayed_payloads_mb": [
                        float(v) for v in scenario["payloads_mb"]
                    ],
                }
            )
            _write_json(target / "metrics.json", report)
            np.savez(target / "trajectory.npz", **trace)
            rows.append(
                _summary_row(
                    scenario,
                    variant,
                    order,
                    report,
                    trace,
                    target / "metrics.json",
                    target / "trajectory.npz",
                )
            )
    payload = {
        "schema_version": 1,
        "diagnostic_only": True,
        "retrained": False,
        "protocol_version": PROTOCOL.version,
        "source_actor_root": str(SOURCE_ROOT.resolve()),
        "records": rows,
    }
    _write_json(OUTPUT_ROOT / "summary.json", payload)
    _write_csv(OUTPUT_ROOT / "summary.csv", rows)
    print(OUTPUT_ROOT / "summary.csv")
    print(json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
