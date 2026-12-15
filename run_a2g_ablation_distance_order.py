#!/usr/bin/env python3
"""Replay A2G-aware and blind eval-best actors on the Distance-TSP order."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from run_e1_fixed_priga import ActorRun, evaluate_actor
from simulation_protocol import PROTOCOL


ROOT = Path(__file__).resolve().parent
FINAL_ROOT = ROOT / "journal_results" / "e5-final-v13-all-results-v1"
BLIND_SOURCE_ROOT = (
    ROOT
    / "journal_results"
    / "e5-v25-drm-a2g-blind-ablation-short-100ep-v1"
    / "drm_ho_a2g_blind"
    / "baseline"
)
OUTPUT_ROOT = (
    ROOT
    / "journal_results"
    / "e5-v27-drm-a2g-blind-ablation-distance-tsp-v1"
)
LEVELS = ("low", "medium", "high")


def _actor_run(arm: str, level: str) -> ActorRun:
    if arm == "A2G-aware":
        run_dir = FINAL_ROOT / "drm_ho" / level
        actor = run_dir / "actor_eval_best.pth"
        label = f"final v13 DRM-HO A2G-aware eval-best actor; {level}"
    elif arm == "A2G-blind":
        run_dir = BLIND_SOURCE_ROOT / level / "td3_bc"
        actor = run_dir / "models" / "td3_bc_td3_actoreval_best.pth"
        label = f"100ep DRM-HO A2G-blind eval-best actor; {level}"
    else:
        raise ValueError(arm)
    return ActorRun(
        "ca_td3",
        level,
        actor,
        run_dir / "run_config.json",
        run_dir / "eval_history.json",
        label,
    )


def _distance_tsp_order(level: str) -> tuple[int, ...]:
    config = json.loads(
        (
            FINAL_ROOT / "distance_tsp_ca_td3" / level / "run_config.json"
        ).read_text(encoding="utf-8")
    )
    order = tuple(int(value) for value in config["order"])
    if sorted(order) != list(range(1, 9)):
        raise ValueError(f"invalid Distance-TSP order for {level}: {order}")
    return order


def _record(arm: str, level: str, order: tuple[int, ...]) -> dict:
    run = _actor_run(arm, level)
    arm_root = OUTPUT_ROOT / ("aware" if arm == "A2G-aware" else "blind")
    summary = evaluate_actor(
        run,
        arm_root,
        order=order,
    )
    metrics_path = Path(summary["metrics_path"])
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    return {
        "level": level,
        "arm": arm,
        "inspection_order": list(order),
        "inspection_order_source": "Distance-TSP",
        "eval_best_episode": metrics.get("eval_best_episode"),
        "mission_complete": bool(metrics.get("mission_complete", False)),
        "qos_feasible": bool(metrics.get("qos_feasible", False)),
        "visited_inspection_points": int(
            metrics.get("visited_inspection_points", 0)
        ),
        "expected_inspection_points": int(
            metrics.get("expected_inspection_points", 8)
        ),
        "uploaded_mb": float(metrics.get("uploaded_mb", 0.0)),
        "expected_upload_mb": float(
            metrics.get("expected_upload_mb", 0.0)
        ),
        "task_time_s": float(metrics.get("task_time_s", 0.0)),
        "transmission_delay_s": float(
            metrics.get("transmission_delay_s", 0.0)
        ),
        "T_plus_tau_s": (
            float(
                metrics.get("task_time_s", 0.0)
                + metrics.get("transmission_delay_s", 0.0)
            )
            if metrics.get("mission_complete", False)
            else None
        ),
        "max_contiguous_outage_s": float(
            metrics.get(
                "max_continuous_outage_s",
                metrics.get("outage_time_s", 0.0),
            )
        ),
        "mean_uplink_rate_mb_s": float(
            metrics.get("mean_uplink_rate_mb_s", 0.0)
        ),
        "termination_reason": str(
            metrics.get("termination_reason", "")
        ),
        "actor_source": run.source_label,
        "actor_path": str(run.actor.resolve()),
        "trajectory_path": str(
            (
                arm_root / "runs" / "ca_td3" / level / "trajectory.npz"
            ).resolve()
        ),
        "metrics_path": str(metrics_path.resolve()),
    }


def main() -> None:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    records = []
    for level in LEVELS:
        order = _distance_tsp_order(level)
        for arm in ("A2G-aware", "A2G-blind"):
            records.append(_record(arm, level, order))
    records.sort(
        key=lambda item: (
            LEVELS.index(item["level"]),
            item["arm"] != "A2G-aware",
        )
    )
    payload = {
        "schema_version": 1,
        "protocol_version": PROTOCOL.version,
        "note": (
            "Existing A2G-aware and A2G-blind eval-best actors replayed "
            "without retraining on the Distance-TSP inspection order."
        ),
        "records": records,
    }
    (OUTPUT_ROOT / "aware_vs_blind_comparison.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    fields = list(records[0])
    with (OUTPUT_ROOT / "aware_vs_blind_comparison.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)
    print(OUTPUT_ROOT / "aware_vs_blind_comparison.json")
    print(OUTPUT_ROOT / "aware_vs_blind_comparison.csv")


if __name__ == "__main__":
    main()
