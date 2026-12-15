#!/usr/bin/env python3
"""Plot final v13 trajectory executors on the fixed PRIGA order."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
import numpy as np

from simulation_protocol import PROTOCOL


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "journal_results" / "e1-fixed-priga-v13-results-v1"
SUMMARY = DATA_DIR / "summary.json"
FIGURE_ROOT = DATA_DIR / "figures"
SOURCE_ROOT = DATA_DIR / "source_data"
QA_ROOT = DATA_DIR / "qa"
SKILL_SCRIPTS = Path.home() / ".codex" / "skills" / "nature-figure" / "scripts"

LEVELS = ("low", "medium", "high")
LEVEL_LABELS = {"low": "Low", "medium": "Medium", "high": "High"}
METHODS = ("ca_td3", "eega_td3", "capud_ppo", "sa_d3qn", "mco_astar")
METHOD_LABELS = {
    "ca_td3": "CA-TD3",
    "eega_td3": "EEGA-TD3",
    "capud_ppo": "CAPUD-PPO",
    "sa_d3qn": "SA-D3QN",
    "mco_astar": "MCO-A*",
}
METHOD_COLORS = {
    "ca_td3": "#1565C0",
    "eega_td3": "#6A4C93",
    "capud_ppo": "#C2185B",
    "sa_d3qn": "#F57C00",
    "mco_astar": "#2E7D32",
}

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
        "axes.spines.right": True,
        "axes.spines.top": True,
        "axes.linewidth": 0.65,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.major.width": 0.55,
        "ytick.major.width": 0.55,
    }
)


def _records() -> dict[tuple[str, str], dict]:
    payload = json.loads(SUMMARY.read_text(encoding="utf-8"))
    return {
        (record["method_id"], record["level"]): record
        for record in payload["records"]
    }


def _positions(path: str) -> np.ndarray:
    with np.load(path, allow_pickle=False) as payload:
        positions = np.asarray(payload["positions"], dtype=float)
    if float(np.nanmax(np.abs(positions))) <= 30.0:
        positions = positions * 100.0
    return positions[:, :2]


def _available(record: dict) -> bool:
    return bool(
        record.get("trajectory_path")
        and record.get("mission_complete") is not None
        and Path(record["trajectory_path"]).is_file()
    )


def _style_axis(axis, title: str) -> None:
    axis.set_xlim(0.0, float(PROTOCOL.area_m))
    axis.set_ylim(0.0, float(PROTOCOL.area_m))
    axis.set_aspect("equal", adjustable="box")
    ticks = [0.0, 500.0, 1000.0, 1500.0, 2000.0]
    axis.set_xticks(ticks)
    axis.set_yticks(ticks)
    axis.set_xlabel("X (m)", labelpad=2.0)
    axis.set_ylabel("Y (m)", labelpad=2.0)
    axis.set_title(title, pad=4.5, fontweight="normal")
    axis.grid(False)
    for side in ("left", "right", "bottom", "top"):
        axis.spines[side].set_visible(True)
        axis.spines[side].set_linewidth(0.65)


def _draw_landmarks(axis) -> None:
    nodes = np.asarray(PROTOCOL.inspection_xy_m, dtype=float)
    start = np.asarray(PROTOCOL.start_xy_m, dtype=float)
    end = np.asarray(PROTOCOL.end_xy_m, dtype=float)
    axis.scatter(
        nodes[:, 0],
        nodes[:, 1],
        marker="^",
        s=31,
        facecolor="#F5F5F5",
        edgecolor="#303030",
        linewidth=0.60,
        zorder=8,
        rasterized=False,
    )
    axis.scatter(
        [start[0]],
        [start[1]],
        marker="o",
        s=31,
        facecolor="#D32F2F",
        edgecolor="white",
        linewidth=0.55,
        zorder=10,
        rasterized=False,
    )
    axis.scatter(
        [end[0]],
        [end[1]],
        marker="s",
        s=29,
        facecolor="#F57C00",
        edgecolor="white",
        linewidth=0.55,
        zorder=10,
        rasterized=False,
    )


def _label(record: dict, method: str) -> str:
    label = METHOD_LABELS[method]
    if not record.get("trajectory_path"):
        return label + " (unavailable)"
    if not record.get("mission_complete", False):
        label += " (unfeasible)"
    return label


def _legend_handles(records: list[dict]) -> list[Line2D]:
    handles = [
        Line2D(
            [],
            [],
            marker="o",
            linestyle="none",
            markersize=4.1,
            markerfacecolor="#D32F2F",
            markeredgecolor="white",
            markeredgewidth=0.5,
            label="Start",
        ),
        Line2D(
            [],
            [],
            marker="^",
            linestyle="none",
            markersize=4.1,
            markerfacecolor="#303030",
            markeredgecolor="#303030",
            markeredgewidth=0.5,
            label="Inspection point",
        ),
        Line2D(
            [],
            [],
            marker="s",
            linestyle="none",
            markersize=3.8,
            markerfacecolor="#F57C00",
            markeredgecolor="white",
            markeredgewidth=0.5,
            label="End",
        ),
    ]
    for record in records:
        handles.append(
            Line2D(
                [],
                [],
                color=METHOD_COLORS[record["method_id"]],
                linewidth=1.20,
                linestyle="-",
                label=_label(record, record["method_id"]),
            )
        )
    return handles


def _add_legend(axis, handles: list[Line2D]):
    marker_symbols = {"o": "●", "s": "■", "^": "▲"}
    proxies = []
    colors = []
    for handle in handles:
        marker = handle.get_marker()
        if marker in marker_symbols:
            symbol = marker_symbols[marker]
            color = handle.get_markerfacecolor()
        else:
            symbol = "—"
            color = handle.get_color()
        proxy = Line2D([], [], linestyle="none", color="none")
        proxy.set_label(f"{symbol} {handle.get_label()}")
        proxies.append(proxy)
        colors.append(color)
    figure = axis.figure
    legend = figure.legend(
        handles=proxies,
        loc="upper right",
        bbox_to_anchor=(0.965, 0.995),
        bbox_transform=figure.transFigure,
        borderaxespad=0.0,
        ncol=2,
        prop=FontProperties(family="Times New Roman", size=5.25),
        frameon=True,
        fancybox=False,
        framealpha=0.82,
        facecolor="white",
        edgecolor="#A6A6A6",
        handlelength=0.0,
        handletextpad=0.0,
        columnspacing=0.6,
        borderpad=0.16,
        labelspacing=0.08,
    )
    legend.get_frame().set_linewidth(0.5)
    legend.set_zorder(20)
    for text, color in zip(legend.get_texts(), colors):
        text.set_color(color)
    return legend


def _write_source(
    records: dict[tuple[str, str], dict],
) -> None:
    SOURCE_ROOT.mkdir(parents=True, exist_ok=True)
    rows = []
    arrays = {}
    for method in METHODS:
        for level in LEVELS:
            record = records[(method, level)]
            if not _available(record):
                continue
            positions = _positions(record["trajectory_path"])
            with np.load(
                record["trajectory_path"],
                allow_pickle=False,
            ) as payload:
                times = np.asarray(payload["time_s"], dtype=float)
            prefix = f"{method}_{level}"
            arrays[f"{prefix}_positions_m"] = positions
            arrays[f"{prefix}_time_s"] = times
            for step, (position, time_s) in enumerate(zip(positions, times)):
                rows.append(
                    {
                        "method": METHOD_LABELS[method],
                        "level": level,
                        "step": step,
                        "time_s": float(time_s),
                        "x_m": float(position[0]),
                        "y_m": float(position[1]),
                    }
                )
    np.savez_compressed(
        SOURCE_ROOT / "e1_fixed_priga_v13_trajectories.npz",
        **arrays,
    )
    with (SOURCE_ROOT / "e1_fixed_priga_v13_trajectories.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _plot_level(
    records: dict[tuple[str, str], dict],
    level: str,
) -> Path:
    level_records = [records[(method, level)] for method in METHODS]
    figure, axis = plt.subplots(1, 1, figsize=(89 / 25.4, 4.15))
    figure.subplots_adjust(left=0.145, right=0.965, bottom=0.145, top=0.840)
    _style_axis(
        axis,
        f"{LEVEL_LABELS[level]} ({PROTOCOL.payloads(level).sum():.0f} MB)",
    )
    _draw_landmarks(axis)
    for record in level_records:
        if not _available(record):
            continue
        positions = _positions(record["trajectory_path"])
        axis.plot(
            positions[:, 0],
            positions[:, 1],
            color=METHOD_COLORS[record["method_id"]],
            linewidth=1.18,
            solid_capstyle="round",
            solid_joinstyle="round",
            zorder=5,
            rasterized=False,
        )
        if not record["mission_complete"]:
            axis.plot(
                positions[-1, 0],
                positions[-1, 1],
                marker="x",
                markersize=5.7,
                markeredgewidth=1.15,
                color="#000000",
                linestyle="none",
                zorder=12,
                rasterized=False,
            )
    _add_legend(axis, _legend_handles(level_records))

    FIGURE_ROOT.mkdir(parents=True, exist_ok=True)
    QA_ROOT.mkdir(parents=True, exist_ok=True)
    stem = FIGURE_ROOT / f"e1_trajectory_algorithms_{level}"
    sys.path.insert(0, str(SKILL_SCRIPTS))
    from audit_panel_alignment import require_matplotlib_panel_alignment

    figure.canvas.draw()
    require_matplotlib_panel_alignment(
        figure,
        json_out=QA_ROOT / f"{stem.name}.alignment.json",
        overlay_svg=QA_ROOT / f"{stem.name}.alignment.svg",
        tolerance_pt=1.5,
        gutter_tolerance_pt=1.5,
        require_panel_labels=False,
        axes=[axis],
        strict=True,
    )
    figure.savefig(
        stem.with_suffix(".pdf"),
        dpi=1200,
        bbox_inches="tight",
        pad_inches=0.015,
    )
    figure.savefig(
        stem.with_suffix(".svg"),
        bbox_inches="tight",
        pad_inches=0.015,
    )
    figure.savefig(
        stem.with_suffix(".png"),
        dpi=600,
        bbox_inches="tight",
        pad_inches=0.015,
    )
    figure.savefig(
        stem.with_suffix(".tiff"),
        dpi=600,
        bbox_inches="tight",
        pad_inches=0.015,
        pil_kwargs={"compression": "tiff_lzw"},
    )
    plt.close(figure)
    return stem


def main() -> None:
    records = _records()
    _write_source(records)
    figures = []
    for level in LEVELS:
        stem = _plot_level(records, level)
        figures.append(
            {
                "level": level,
                "stem": str(stem.resolve()),
            }
        )
    manifest = {
        "schema_version": 1,
        "source_summary": str(SUMMARY.resolve()),
        "fixed_inspection_order": [1, 8, 6, 5, 3, 2, 7, 4],
        "source_data_csv": str(
            (
                SOURCE_ROOT / "e1_fixed_priga_v13_trajectories.csv"
            ).resolve()
        ),
        "figures": figures,
        "unavailable": {},
    }
    (SOURCE_ROOT / "e1_fixed_priga_v13_plot_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
