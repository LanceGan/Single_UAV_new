#!/usr/bin/env python3
"""Plot E1 trajectory executors on the common PRIGA inspection order."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from plot_e5_final_six_trajectories import (
    _draw_landmarks,
    _positions,
    _style_axis,
)
from simulation_protocol import PROTOCOL
from trajectory_legend import add_internal_legend


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "journal_results" / "e1-fixed-priga-component-results-v1"
RUN_DIR = DATA_DIR / "runs"
FIGURE_DIR = DATA_DIR / "figures"
SOURCE_DIR = DATA_DIR / "source_data"
QA_DIR = DATA_DIR / "qa"
SKILL_SCRIPTS = (
    Path.home() / ".codex" / "skills" / "nature-figure" / "scripts"
)

LEVELS = ("low", "medium", "high")
METHODS = (
    ("ca_td3", "CA-TD3", "#1565C0"),
    ("capud_ppo", "CAPUD-PPO", "#C2185B"),
    ("sa_d3qn", "SA-D3QN", "#F57C00"),
    ("mco_astar", "MCO-A*", "#2E7D32"),
)
LEVEL_LABELS = {"low": "Low", "medium": "Medium", "high": "High"}

mpl.rcParams.update(
    {
        "font.family": ["Times New Roman", "Times", "DejaVu Serif"],
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.size": 7.0,
        "axes.labelsize": 6.6,
        "axes.titlesize": 7.4,
        "xtick.labelsize": 6.0,
        "ytick.labelsize": 6.0,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": 0.65,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.major.width": 0.55,
        "ytick.major.width": 0.55,
    }
)


def _load_records() -> list[dict]:
    records = []
    for method_id, method, color in METHODS:
        for level in LEVELS:
            run = RUN_DIR / method_id / level
            metrics = json.loads(
                (run / "metrics.json").read_text(encoding="utf-8")
            )
            records.append(
                {
                    "method_id": method_id,
                    "method": method,
                    "color": color,
                    "level": level,
                    "complete": bool(
                        metrics.get("mission_complete", False)
                    ),
                    "qos_feasible": bool(
                        metrics.get("qos_feasible", False)
                    ),
                    "visited_inspection_points": int(
                        metrics.get("visited_inspection_points", 0)
                    ),
                    "expected_inspection_points": int(
                        metrics.get("expected_inspection_points", 8)
                    ),
                    "task_time_s": float(
                        metrics.get("task_time_s", 0.0)
                    ),
                    "transmission_delay_s": float(
                        metrics.get("transmission_delay_s", 0.0)
                    ),
                    "max_contiguous_outage_s": float(
                        metrics.get(
                            "outage_time_s",
                            metrics.get("max_continuous_outage_s", 0.0),
                        )
                    ),
                    "trajectory_path": str(
                        (run / "trajectory.npz").resolve()
                    ),
                }
            )
    return records


def _line_label(record: dict) -> str:
    label = record["method"]
    if not record["complete"]:
        label += " (unfeasible)"
    return label


def _legend_handles(records: list[dict]) -> list[Line2D]:
    handles = [
        Line2D(
            [], [], marker="o", linestyle="none",
            markerfacecolor="#D94B3D", markeredgecolor="white",
            markeredgewidth=0.5, markersize=4.3, label="Start",
        ),
        Line2D(
            [], [], marker="^", linestyle="none",
            markerfacecolor="#303030", markeredgecolor="#303030",
            markersize=4.1, label="Inspection point",
        ),
        Line2D(
            [], [], marker="s", linestyle="none",
            markerfacecolor="#F57C00", markeredgecolor="white",
            markeredgewidth=0.5, markersize=3.9, label="End",
        ),
    ]
    handles.extend(
        Line2D(
            [], [], color=record["color"],
            linewidth=1.25, linestyle="-",
            label=_line_label(record),
        )
        for record in records
    )
    return handles


def _write_source(records: list[dict]) -> None:
    SOURCE_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    arrays = {}
    for record in records:
        level = record["level"]
        method_id = record["method_id"]
        positions = _positions(Path(record["trajectory_path"]))
        with np.load(
            record["trajectory_path"], allow_pickle=False
        ) as payload:
            time_s = np.asarray(payload["time_s"], dtype=float)
        prefix = f"{method_id}_{level}"
        arrays[f"{prefix}_positions_m"] = positions
        arrays[f"{prefix}_time_s"] = time_s
        for step, (point, time_value) in enumerate(zip(positions, time_s)):
            rows.append(
                {
                    "method": record["method"],
                    "level": level,
                    "step": step,
                    "time_s": float(time_value),
                    "x_m": float(point[0]),
                    "y_m": float(point[1]),
                }
            )
    np.savez_compressed(
        SOURCE_DIR / "e1_fixed_priga_trajectories.npz",
        **arrays,
    )
    with (SOURCE_DIR / "e1_fixed_priga_trajectories.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (SOURCE_DIR / "e1_fixed_priga_trajectories.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "protocol_version": PROTOCOL.version,
                "fixed_inspection_order": [1, 8, 6, 5, 3, 2, 7, 4],
                "records": records,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


def _save_formats(figure, stem: Path, axis) -> None:
    sys.path.insert(0, str(SKILL_SCRIPTS))
    from audit_panel_alignment import require_matplotlib_panel_alignment

    qa_stem = QA_DIR / stem.name
    figure.canvas.draw()
    require_matplotlib_panel_alignment(
        figure,
        axes=[axis],
        panel_ids=["a"],
        json_out=qa_stem.with_suffix(".alignment.json"),
        overlay_svg=qa_stem.with_suffix(".alignment.svg"),
        require_panel_labels=False,
        strict=True,
    )
    figure.savefig(stem.with_suffix(".pdf"), bbox_inches=None)
    figure.savefig(stem.with_suffix(".svg"), bbox_inches=None)
    figure.savefig(stem.with_suffix(".png"), dpi=600, bbox_inches=None)
    figure.savefig(
        stem.with_suffix(".tiff"),
        dpi=600,
        bbox_inches=None,
        pil_kwargs={"compression": "tiff_lzw"},
    )
    plt.close(figure)


def _plot_level(records: list[dict], level: str) -> Path:
    figure, axis = plt.subplots(1, 1, figsize=(89 / 25.4, 3.90))
    figure.subplots_adjust(left=0.16, right=0.96, bottom=0.15, top=0.90)
    _style_axis(
        axis,
        (
            f"{LEVEL_LABELS[level]} "
            f"({PROTOCOL.payloads(level).sum():.0f} MB)"
        ),
    )
    _draw_landmarks(axis)
    level_records = [
        record for record in records if record["level"] == level
    ]
    for record in level_records:
        positions = _positions(Path(record["trajectory_path"]))
        axis.plot(
            positions[:, 0],
            positions[:, 1],
            color=record["color"],
            linestyle="-",
            linewidth=1.25,
            solid_capstyle="round",
            solid_joinstyle="round",
            zorder=6,
        )
        if not record["complete"]:
            axis.plot(
                positions[-1, 0],
                positions[-1, 1],
                marker="x",
                markersize=6.0,
                markeredgewidth=1.25,
                color="#000000",
                linestyle="none",
                zorder=10,
            )
    add_internal_legend(
        axis,
        _legend_handles(level_records),
        ncol=1,
        fontsize=5.3,
        loc="upper right",
        bbox_to_anchor=(0.985, 0.985),
        framealpha=0.92,
    )
    stem = FIGURE_DIR / f"e1_trajectory_algorithms_{level}"
    _save_formats(figure, stem, axis)
    return stem


def main() -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    QA_DIR.mkdir(parents=True, exist_ok=True)
    records = _load_records()
    _write_source(records)
    for level in LEVELS:
        stem = _plot_level(records, level)
        print(stem.with_suffix(".pdf"))


if __name__ == "__main__":
    main()
