#!/usr/bin/env python3
"""Plot all-Lookahead-On visible and original v14-blind E3 trajectories."""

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
    / "e3-a2g-ablation-e2e-visible-v14-blind-v1"
)
VISIBLE_PLOT_ROOT = (
    ROOT
    / "journal_results"
    / "drm-ho-lookahead-on-all-levels-v1"
    / "data"
)
FIGURE_DIR = DATA_ROOT / "figures"
SOURCE_DIR = DATA_ROOT / "source_data"

base.FIGURE_DIR = FIGURE_DIR
base.SOURCE_DIR = SOURCE_DIR


def _plot_records() -> list[dict]:
    records = []
    for level in base.LEVELS:
        visible_metrics = json.loads(
            (VISIBLE_PLOT_ROOT / level / "metrics.json").read_text()
        )
        blind_metrics = json.loads(
            (DATA_ROOT / "blind" / level / "metrics.json").read_text()
        )
        for arm, metrics, trajectory_path in (
            (
                "visible",
                visible_metrics,
                VISIBLE_PLOT_ROOT / level / "trajectory.npz",
            ),
            (
                "blind",
                blind_metrics,
                DATA_ROOT / "blind" / level / "trajectory.npz",
            ),
        ):
            completed = bool(metrics["mission_complete"])
            task_time = float(metrics["task_time_s"])
            delay = float(metrics["transmission_delay_s"])
            records.append(
                {
                    "level": level,
                    "method": (
                        "A2G-aware"
                        if arm == "visible"
                        else "A2G-blind"
                    ),
                    "complete": completed,
                    "qos_feasible": bool(metrics["qos_feasible"]),
                    "visited_inspection_points": int(
                        metrics.get("visited_inspection_points", 0)
                    ),
                    "expected_inspection_points": int(
                        metrics.get("expected_inspection_points", 8)
                    ),
                    "uploaded_mb": float(metrics.get("uploaded_mb", 0.0)),
                    "task_time_s": task_time,
                    "transmission_delay_s": delay,
                    "objective_s": task_time + delay,
                    "max_contiguous_outage_s": float(
                        metrics["outage_time_s"]
                    ),
                    "mean_uplink_rate_mb_s": float(
                        metrics["mean_upload_rate_mb_s"]
                    ),
                    "trajectory_path": str(trajectory_path),
                }
            )
    return records


def _contact_sheet(panel_paths: list[Path], target: Path) -> None:
    from PIL import Image

    images = [Image.open(path).convert("RGB") for path in panel_paths]
    width = sum(image.width for image in images) + 24 * (len(images) - 1)
    height = max(image.height for image in images)
    canvas = Image.new("RGB", (width, height), "white")
    x = 0
    for image in images:
        canvas.paste(image, (x, 0))
        x += image.width + 24
    canvas.save(target, dpi=(600, 600))


def main() -> None:
    maps = FinalRadioMaps(PROTOCOL.map_directory)
    records = _plot_records()
    if len(records) != 6:
        raise ValueError(f"expected six records, got {len(records)}")
    base._write_source(records, maps)
    base.write_panels(records, maps)

    manifest = []
    panel_paths = []
    for level, panel in base.PANEL_IDS.items():
        old_stem = FIGURE_DIR / f"e3_a2g_trajectories_v5_panel_{panel}"
        new_stem = (
            FIGURE_DIR / f"e3_a2g_trajectories_v14blind_panel_{panel}"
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
        panel_paths.append(new_stem.with_suffix(".png"))
        manifest.append(
            {
                "level": level,
                "panel": panel,
                "stem": str(new_stem.resolve()),
            }
        )

    for suffix in (".csv", ".npz", ".json"):
        current = SOURCE_DIR / f"e3_a2g_trajectories_current{suffix}"
        target = SOURCE_DIR / f"e3_a2g_trajectories_v14blind{suffix}"
        if current.exists():
            current.replace(target)

    _contact_sheet(
        panel_paths,
        FIGURE_DIR / "e3_a2g_trajectories_v14blind_contact_sheet.png",
    )
    (DATA_ROOT / "figure_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 2,
                "protocol_version": PROTOCOL.version,
                "background": "A2G mean SNR (dB)",
                "visible_source": (
                    "DRM-HO Lookahead-On eval_best at all three levels, "
                    "matching the E2E trajectory-figure configuration"
                ),
                "blind_source": (
                    "original v14 100-episode A2G-blind eval-best result"
                ),
                "table_note": (
                    "metrics_table.tex and summary.json retain the mixed "
                    "Lookahead E2E visible arm for the data table; figures "
                    "follow the all-Lookahead-On E2E trajectory plot."
                ),
                "legend_labels": {
                    "visible": "A2G-aware",
                    "blind": "A2G-blind",
                },
                "figures": manifest,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    for item in manifest:
        print(item["stem"] + ".pdf")


if __name__ == "__main__":
    main()
