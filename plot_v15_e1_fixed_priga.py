#!/usr/bin/env python3
"""Plot the v15 fixed-PRIGA trajectory-executor comparison."""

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
DATA_ROOT = (
    ROOT
    / "journal_results"
    / "e1-fixed-priga-v15-evalbest-replay-v1"
)
SUMMARY = DATA_ROOT / "summary.json"
FIGURE_ROOT = DATA_ROOT / "figures"
SOURCE_ROOT = DATA_ROOT / "source_data"
QA_ROOT = DATA_ROOT / "qa"
SKILL_SCRIPTS = (
    Path.home() / ".codex" / "skills" / "nature-figure" / "scripts"
)

LEVELS = ("low", "medium", "high")
METHODS = ("ca_td3", "eega_td3", "capud_ppo", "sa_d3qn", "mco_astar")
METHOD_LABELS = {
    "ca_td3": "CA-TD3",
    "eega_td3": "Algorithm in [33]",
    "capud_ppo": "Algorithm in [34]",
    "sa_d3qn": "Algorithm in [35]",
    "mco_astar": "Algorithm in [32]",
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


def _positions(path: Path) -> np.ndarray:
    with np.load(path, allow_pickle=False) as payload:
        key = "positions" if "positions" in payload.files else "positions_m"
        positions = np.asarray(payload[key], dtype=float)[:, :2]
    if key == "positions" and float(np.nanmax(np.abs(positions))) <= 30.0:
        positions = positions * 100.0
    return positions


def _draw_landmarks(axis) -> None:
    nodes = np.asarray(PROTOCOL.inspection_xy_m, dtype=float)
    start = np.asarray(PROTOCOL.start_xy_m, dtype=float)
    end = np.asarray(PROTOCOL.end_xy_m, dtype=float)
    axis.scatter(
        nodes[:, 0], nodes[:, 1], marker="^", s=31,
        facecolor="#F5F5F5", edgecolor="#303030", linewidth=0.60, zorder=8,
    )
    axis.scatter(
        [start[0]], [start[1]], marker="o", s=31,
        facecolor="#D32F2F", edgecolor="white", linewidth=0.55, zorder=10,
    )
    axis.scatter(
        [end[0]], [end[1]], marker="s", s=29,
        facecolor="#F57C00", edgecolor="white", linewidth=0.55, zorder=10,
    )


def _legend_handles(records: dict[str, dict]) -> list[Line2D]:
    handles = [
        Line2D([], [], marker="o", linestyle="none", markersize=4.1,
               markerfacecolor="#D32F2F", markeredgecolor="white",
               label="Start"),
        Line2D([], [], marker="^", linestyle="none", markersize=4.1,
               markerfacecolor="#303030", markeredgecolor="#303030",
               label="Inspection point"),
        Line2D([], [], marker="s", linestyle="none", markersize=3.8,
               markerfacecolor="#F57C00", markeredgecolor="white", label="End"),
    ]
    for method in METHODS:
        label = METHOD_LABELS[method]
        if not records[method]["mission_complete"]:
            label += " (unfeasible)"
        handles.append(
            Line2D(
                [], [], color=METHOD_COLORS[method], linewidth=1.15,
                label=label,
            )
        )
    return handles


def _add_legend(axis, handles: list[Line2D]) -> None:
    marker_symbols = {"o": "●", "s": "■", "^": "▲"}
    proxies = []
    colors = []
    for handle in handles:
        marker = handle.get_marker()
        symbol = marker_symbols.get(marker, "—")
        color = (
            handle.get_markerfacecolor()
            if marker in marker_symbols
            else handle.get_color()
        )
        proxy = Line2D([], [], linestyle="none", color="none")
        proxy.set_label(f"{symbol} {handle.get_label()}")
        proxies.append(proxy)
        colors.append(color)
    legend = axis.legend(
        handles=proxies,
        loc="upper right",
        bbox_to_anchor=(0.988, 0.988),
        borderaxespad=0.0,
        ncol=2,
        prop=FontProperties(family="DejaVu Serif", size=5.15),
        frameon=True,
        fancybox=False,
        framealpha=0.88,
        facecolor="white",
        edgecolor="#A6A6A6",
        handlelength=0.0,
        handletextpad=0.0,
        columnspacing=0.55,
        borderpad=0.16,
        labelspacing=0.08,
    )
    legend.get_frame().set_linewidth(0.5)
    legend.set_zorder(20)
    for text, color in zip(legend.get_texts(), colors):
        text.set_color(color)


def _save_formats(figure, stem: Path, axis) -> None:
    sys.path.insert(0, str(SKILL_SCRIPTS))
    from audit_panel_alignment import require_matplotlib_panel_alignment

    FIGURE_ROOT.mkdir(parents=True, exist_ok=True)
    QA_ROOT.mkdir(parents=True, exist_ok=True)
    figure.canvas.draw()
    require_matplotlib_panel_alignment(
        figure,
        axes=[axis],
        panel_ids=["a"],
        json_out=QA_ROOT / stem.with_suffix(".alignment.json").name,
        overlay_svg=QA_ROOT / stem.with_suffix(".alignment.svg").name,
        require_panel_labels=False,
        strict=True,
    )
    figure.savefig(stem.with_suffix(".pdf"), dpi=1200,
                   bbox_inches="tight", pad_inches=0.015)
    figure.savefig(stem.with_suffix(".svg"), dpi=1200,
                   bbox_inches="tight", pad_inches=0.015)
    figure.savefig(stem.with_suffix(".png"), dpi=600,
                   bbox_inches="tight", pad_inches=0.015)
    figure.savefig(
        stem.with_suffix(".tiff"),
        dpi=600,
        bbox_inches="tight",
        pad_inches=0.015,
        pil_kwargs={"compression": "tiff_lzw"},
    )
    plt.close(figure)


def main() -> None:
    payload = json.loads(SUMMARY.read_text(encoding="utf-8"))
    records = {
        (record["method_id"], record["level"]): record
        for record in payload["records"]
    }
    SOURCE_ROOT.mkdir(parents=True, exist_ok=True)
    rows = []
    arrays = {}
    figures = []

    for level in LEVELS:
        level_records = {
            method: records[(method, level)] for method in METHODS
        }
        figure, axis = plt.subplots(1, 1, figsize=(89 / 25.4, 3.55))
        figure.subplots_adjust(
            left=0.145, right=0.965, bottom=0.145, top=0.970
        )
        axis.set_xlim(0.0, float(PROTOCOL.area_m))
        axis.set_ylim(0.0, float(PROTOCOL.area_m))
        axis.set_aspect("equal", adjustable="box")
        axis.set_xticks([0.0, 500.0, 1000.0, 1500.0, 2000.0])
        axis.set_yticks([0.0, 500.0, 1000.0, 1500.0, 2000.0])
        axis.set_xlabel("X (m)", labelpad=2.0)
        axis.set_ylabel("Y (m)", labelpad=2.0)
        axis.grid(False)
        for spine in axis.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(0.65)
        _draw_landmarks(axis)

        for method in METHODS:
            path = DATA_ROOT / method / level / "trajectory.npz"
            positions = _positions(path)
            with np.load(path, allow_pickle=False) as trace:
                times = np.asarray(trace["time_s"], dtype=float)
            prefix = f"{method}_{level}"
            arrays[f"{prefix}_positions_m"] = positions
            arrays[f"{prefix}_time_s"] = times
            for index, (position, time_s) in enumerate(zip(positions, times)):
                rows.append(
                    {
                        "method": METHOD_LABELS[method],
                        "level": level,
                        "step": index,
                        "time_s": float(time_s),
                        "x_m": float(position[0]),
                        "y_m": float(position[1]),
                    }
                )
            axis.plot(
                positions[:, 0],
                positions[:, 1],
                color=METHOD_COLORS[method],
                linewidth=1.12,
                solid_capstyle="round",
                solid_joinstyle="round",
                zorder=5,
            )
            if not level_records[method]["mission_complete"]:
                axis.plot(
                    positions[-1, 0],
                    positions[-1, 1],
                    marker="x",
                    markersize=5.4,
                    markeredgewidth=1.1,
                    color="black",
                    linestyle="none",
                    zorder=12,
                )
        _add_legend(axis, _legend_handles(level_records))
        stem = FIGURE_ROOT / f"e1_trajectory_algorithms_{level}"
        _save_formats(figure, stem, axis)
        figures.append({"level": level, "stem": str(stem.resolve())})

    np.savez_compressed(
        SOURCE_ROOT / "e1_fixed_priga_v15_trajectories.npz",
        **arrays,
    )
    with (SOURCE_ROOT / "e1_fixed_priga_v15_trajectories.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (FIGURE_ROOT / "e1_trajectory_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 2,
                "experiment": "E1 fixed-PRIGA trajectory executors",
                "source_summary": str(SUMMARY.resolve()),
                "fixed_orders": payload["fixed_orders"],
                "drm_ho_variants": {
                    "low": "Lookahead-On",
                    "medium": "Lookahead-On",
                    "high": "Lookahead-Off",
                },
                "figures": figures,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    for item in figures:
        print(item["stem"] + ".pdf")


if __name__ == "__main__":
    main()
