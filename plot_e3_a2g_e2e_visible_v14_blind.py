#!/usr/bin/env python3
"""Plot E2E-matched visible and original v14-blind E3 trajectories."""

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
FIGURE_DIR = DATA_ROOT / "figures"
SOURCE_DIR = DATA_ROOT / "source_data"

base.FIGURE_DIR = FIGURE_DIR
base.SOURCE_DIR = SOURCE_DIR


def _plot_records() -> list[dict]:
    payload = json.loads((DATA_ROOT / "summary.json").read_text())
    records = []
    for record in payload["records"]:
        arm = str(record["arm"])
        level = str(record["level"])
        records.append(
            {
                "level": level,
                "method": (
                    "A2G-aware"
                    if arm == "visible"
                    else "A2G-blind"
                ),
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
                    record["table_rate_mb_s"]
                ),
                "trajectory_path": str(
                    DATA_ROOT / arm / level / "trajectory.npz"
                ),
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
                    "latest mixed E2E DRM-HO eval-best data: "
                    "Low/Medium Lookahead-On; High Lookahead-Off"
                ),
                "blind_source": (
                    "original v14 100-episode A2G-blind eval-best result"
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
