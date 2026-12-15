#!/usr/bin/env python3
"""Refresh the A2G ablation comparison with final v13 DRM-HO results."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
BLIND_ROOT = (
    ROOT / "journal_results" / "e5-v25-drm-a2g-blind-ablation-short-100ep-v1"
)
FINAL_ROOT = ROOT / "journal_results" / "e5-final-v13-all-results-v1"
SUMMARY = FINAL_ROOT / "summary.json"
OUTPUT_JSON = BLIND_ROOT / "aware_vs_blind_comparison.json"
OUTPUT_CSV = BLIND_ROOT / "aware_vs_blind_comparison.csv"
LEVELS = ("low", "medium", "high")


def _load(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _mean_rate(path: Path) -> float:
    with np.load(path, allow_pickle=False) as payload:
        return float(np.mean(np.asarray(payload["data_rate_mb_s"], dtype=float)))


def main() -> None:
    summary = _load(SUMMARY)
    aware = {
        record["level"]: record
        for record in summary["records"]
        if record["method_id"] == "drm_ho"
    }
    old = _load(OUTPUT_JSON)
    blind = {
        record["level"]: record
        for record in old["records"]
        if record["arm"] == "A2G-blind"
    }
    records = []
    for level in LEVELS:
        final = aware[level]
        final_run = FINAL_ROOT / "drm_ho" / level
        records.append(
            {
                "level": level,
                "arm": "A2G-aware",
                "episodes": 1000,
                "eval_best_episode": final["eval_best_episode"],
                "mission_complete": final["mission_complete"],
                "visited_inspection_points": final[
                    "visited_inspection_points"
                ],
                "uploaded_mb": final["uploaded_mb"],
                "task_time_s": final["task_time_s"],
                "transmission_delay_s": final["transmission_delay_s"],
                "T_plus_tau_s": final["task_time_s"]
                + final["transmission_delay_s"],
                "max_contiguous_outage_s": final["cmax_s"],
                "qos_feasible": final["qos_feasible"],
                "mean_uplink_rate_mb_s": _mean_rate(
                    final_run / "trajectory.npz"
                ),
                "source": str(
                    (final_run / "metrics.json").resolve()
                ),
            }
        )
        records.append(blind[level])

    payload = {
        "schema_version": 2,
        "note": (
            "A2G-aware branch updated to final-v13 DRM-HO eval-best results; "
            "A2G-blind remains the completed 100-episode short ablation."
        ),
        "records": records,
        "metric_definitions": old["metric_definitions"],
    }
    OUTPUT_JSON.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    fields = list(records[0])
    with OUTPUT_CSV.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(records)
    print(OUTPUT_JSON)


if __name__ == "__main__":
    main()
