#!/usr/bin/env python3
"""Plot the v15 A2G-visible versus A2G-blind trajectory ablation."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")

from journal.final_radio_maps import FinalRadioMaps
import plot_e3_a2g_ablation_current as base
from simulation_protocol import PROTOCOL


ROOT = Path(__file__).resolve().parent
DATA_ROOT = (
    ROOT
    / "journal_results"
    / "e3-v15-a2g-blind-ablation-v1"
)
FIGURE_DIR = DATA_ROOT / "figures"
SOURCE_DIR = DATA_ROOT / "source_data"

base.FIGURE_DIR = FIGURE_DIR
base.SOURCE_DIR = SOURCE_DIR


def _plot_records() -> list[dict]:
    payload = json.loads((DATA_ROOT / "summary.json").read_text())
    records = []
    for record in payload["records"]:
        method = (
            "A2G-aware"
            if record["setting"] == "A2G-visible"
            else "A2G-blind"
        )
        records.append(
            {
                "level": record["level"],
                "method": method,
                "complete": bool(record["mission_complete"]),
                "qos_feasible": bool(record["qos_feasible"]),
                "visited_inspection_points": int(
                    record["visited_inspection_points"]
                ),
                "expected_inspection_points": int(
                    record["expected_inspection_points"]
                ),
                "uploaded_mb": float(record["uploaded_mb"]),
                "task_time_s": float(record["task_time_s"]),
                "transmission_delay_s": float(
                    record["transmission_delay_s"]
                ),
                "max_contiguous_outage_s": float(
                    record["max_contiguous_outage_s"]
                ),
                "mean_uplink_rate_mb_s": float(
                    record["mean_upload_rate_mb_s"]
                ),
                "trajectory_path": str(
                    DATA_ROOT
                    / ("visible" if method == "A2G-aware" else "blind")
                    / record["level"]
                    / "trajectory.npz"
                ),
            }
        )
    return records


def main() -> None:
    maps = FinalRadioMaps(PROTOCOL.map_directory)
    records = _plot_records()
    base._write_source(records, maps)
    base.write_panels(records, maps)

    manifest = []
    for level, panel in base.PANEL_IDS.items():
        old_stem = (
            FIGURE_DIR
            / f"e3_a2g_trajectories_v5_panel_{panel}"
        )
        new_stem = (
            FIGURE_DIR
            / f"e3_a2g_trajectories_v15_panel_{panel}"
        )
        for suffix in (
            ".pdf",
            ".svg",
            ".png",
            ".tiff",
            ".alignment.json",
            ".alignment.svg",
        ):
            old_path = old_stem.with_suffix(suffix)
            if old_path.exists():
                old_path.replace(new_stem.with_suffix(suffix))
        manifest.append(
            {
                "level": level,
                "panel": panel,
                "stem": str(new_stem.resolve()),
            }
        )

    for suffix in (
        ".csv",
        ".npz",
        ".json",
    ):
        current = SOURCE_DIR / f"e3_a2g_trajectories_current{suffix}"
        target = SOURCE_DIR / f"e3_a2g_trajectories_v15{suffix}"
        if current.exists():
            current.replace(target)

    (DATA_ROOT / "figure_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "protocol_version": PROTOCOL.version,
                "background": "A2G mean SNR (dB)",
                "legend_labels": {
                    "visible": "A2G-aware",
                    "blind": "A2G-blind",
                },
                "figures": manifest,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    for item in manifest:
        print(item["stem"] + ".pdf")


if __name__ == "__main__":
    main()
