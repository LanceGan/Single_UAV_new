"""Render diagnostic trajectory figures for deterministic E5 baselines."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from audit_panel_alignment import require_matplotlib_panel_alignment
from simulation_protocol import PROTOCOL


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "journal_results" / "final-v6" / "diagnostics" / "deterministic_trajectories"
FINAL_MCO = ROOT / "journal_results" / "v6-e5" / "mco_astar_eeap_pso"
FINAL_WU = ROOT / "journal_results" / "final-v6" / "mac" / "wu_astar_pso"
V5_MCO = ROOT / "journal_results" / "v5-deterministic" / "mco-astar"
LEVELS = ("low", "medium", "high")
COLORS = {
    "low": "#4C78A8",
    "medium": "#F58518",
    "high": "#54A24B",
}


def _configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 7,
            "axes.labelsize": 7,
            "axes.titlesize": 8,
            "xtick.labelsize": 6,
            "ytick.labelsize": 6,
            "legend.fontsize": 6,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.7,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
        }
    )


def _load_trace(path: Path, key: str):
    with np.load(path, allow_pickle=False) as payload:
        return {
            "positions": np.asarray(payload[key], dtype=float),
            "time_s": np.asarray(payload["time_s"], dtype=float),
        }


def _current_mco(level: str):
    trace = _load_trace(
        FINAL_MCO / level / "trajectory.npz",
        "positions_world",
    )
    return trace


def _current_wu(level: str):
    return _load_trace(FINAL_WU / level / "trajectory.npz", "positions_world")


def _v5_mco(level: str):
    trace = _load_trace(V5_MCO / level / "trajectory.npz", "positions")
    trace["metrics"] = json.loads(
        (V5_MCO / level / "metrics.json").read_text(encoding="utf-8")
    )
    return trace


def _to_km(world_positions: np.ndarray) -> np.ndarray:
    # Both historical and final World coordinates use 20 units for 2 km.
    return np.asarray(world_positions, dtype=float) / 10.0


def _decorate_axes(ax, inspections_km: np.ndarray, *, old_v5=False):
    start = np.asarray(PROTOCOL.start_xy_m, dtype=float) / 1000.0
    end = np.asarray(PROTOCOL.end_xy_m, dtype=float) / 1000.0
    if old_v5:
        start = np.asarray([2.62, 2.65]) / 10.0
        end = np.asarray([18.95, 11.12]) / 10.0

    ax.scatter(
        inspections_km[:, 0],
        inspections_km[:, 1],
        s=28,
        marker="o",
        facecolor="white",
        edgecolor="#333333",
        linewidth=0.75,
        zorder=5,
    )
    ax.scatter(
        [start[0]],
        [start[1]],
        s=42,
        marker="s",
        facecolor="#222222",
        edgecolor="white",
        linewidth=0.5,
        zorder=7,
    )
    ax.scatter(
        [end[0]],
        [end[1]],
        s=52,
        marker="*",
        facecolor="#D62728",
        edgecolor="white",
        linewidth=0.45,
        zorder=7,
    )
    ax.set_xlim(0.0, 2.0)
    ax.set_ylim(0.0, 2.0)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlabel("x (km)")
    ax.set_ylabel("y (km)")
    ax.grid(color="#E5E5E5", linewidth=0.35, zorder=0)
    ax.set_axisbelow(True)


def _repeats(positions: np.ndarray) -> int:
    return int(
        np.sum(np.linalg.norm(np.diff(positions, axis=0), axis=1) <= 1e-10)
    )


def _plot_final_method(method: str, traces: dict[str, dict], output_stem: str) -> None:
    fig, ax = plt.subplots(figsize=(3.35, 3.55))
    if method == "mco":
        inspections = np.asarray(PROTOCOL.inspection_xy_m, dtype=float) / 1000.0
        title = "MCO-A* + EEAP-PSO"
    else:
        inspections = np.asarray(PROTOCOL.inspection_xy_m, dtype=float) / 1000.0
        title = "Wu A* + PSO"
    repeats = [_repeats(traces[level]["positions"]) for level in LEVELS]
    if method == "mco":
        subtitle = "Hover repeats L/M/H: " + "/".join(str(value) for value in repeats)
    else:
        subtitle = "No extra hover steps at any payload"
    _decorate_axes(ax, inspections)

    widths = {"low": 3.0, "medium": 2.0, "high": 1.0}
    for level in LEVELS:
        points = _to_km(traces[level]["positions"])
        ax.plot(
            points[:, 0],
            points[:, 1],
            color=COLORS[level],
            linewidth=widths[level],
            alpha=0.95,
            solid_capstyle="round",
            label=level.capitalize(),
            zorder=3,
        )

    legend_handles = [
        Patch(
            facecolor=COLORS[level],
            edgecolor=COLORS[level],
            label=level.capitalize(),
        )
        for level in LEVELS
    ]
    legend_handles.extend(
        [
            Line2D([], [], linestyle="None", marker=None, alpha=0.0,
                   label="Start (square)"),
            Line2D([], [], linestyle="None", marker=None, alpha=0.0,
                   label="End (star)"),
        ]
    )
    _add_header_and_legend(fig, title, subtitle, legend_handles)
    fig.subplots_adjust(
        left=0.15,
        right=0.98,
        top=0.72,
        bottom=0.12,
    )
    _save(fig, output_stem)


def _add_header_and_legend(fig, title, subtitle, legend_handles):
    fig.text(
        0.15,
        0.975,
        title,
        ha="left",
        va="top",
        fontsize=8.5,
        fontweight="bold",
    )
    fig.text(
        0.15,
        0.925,
        subtitle,
        ha="left",
        va="top",
        fontsize=6.2,
        color="#333333",
    )
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.56, 0.88),
        ncol=3,
        frameon=True,
        facecolor="white",
        edgecolor="#BFBFBF",
        framealpha=1.0,
        borderpad=0.3,
        labelspacing=0.2,
        columnspacing=0.8,
        handlelength=1.2,
        handletextpad=0.4,
    )


def _plot_v5_mco(traces: dict[str, dict], output_stem: str) -> None:
    fig, ax = plt.subplots(figsize=(3.35, 3.55))
    inspections = (
        np.loadtxt(ROOT / "results" / "datas" / "Users_6.txt")[:, :2]
        / 10.0
    )
    _decorate_axes(ax, inspections, old_v5=True)
    widths = {"low": 3.0, "medium": 2.0, "high": 1.0}
    for level in LEVELS:
        points = _to_km(traces[level]["positions"])
        ax.plot(
            points[:, 0],
            points[:, 1],
            color=COLORS[level],
            lw=widths[level],
            alpha=0.95,
            solid_capstyle="round",
            zorder=3,
        )

    legend_handles = [
        Patch(
            facecolor=COLORS[level],
            edgecolor=COLORS[level],
            label=level.capitalize(),
        )
        for level in LEVELS
    ]
    _add_header_and_legend(
        fig,
        "V5 MCO-A* (historical)",
        "Low uses a different inspection order",
        legend_handles,
    )
    fig.subplots_adjust(
        left=0.15,
        right=0.98,
        top=0.72,
        bottom=0.12,
    )
    _save(fig, output_stem)


def _save(fig, output_stem: str) -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    stem = OUTPUT / output_stem
    require_matplotlib_panel_alignment(
        fig,
        json_out=f"{stem}.alignment.json",
        overlay_svg=f"{stem}.alignment.svg",
        tolerance_pt=1.5,
        gutter_tolerance_pt=1.5,
        require_panel_labels=False,
        strict=True,
    )
    fig.savefig(f"{stem}.svg", bbox_inches="tight", pad_inches=0.03)
    fig.savefig(f"{stem}.pdf", bbox_inches="tight", pad_inches=0.03)
    fig.savefig(f"{stem}.png", dpi=450, bbox_inches="tight", pad_inches=0.03)
    fig.savefig(f"{stem}.tiff", dpi=600, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


def main() -> None:
    _configure_style()
    _plot_final_method(
        "mco",
        {level: _current_mco(level) for level in LEVELS},
        "final_v6_mco_astar_eeap_pso",
    )
    _plot_final_method(
        "wu",
        {level: _current_wu(level) for level in LEVELS},
        "final_v6_wu_astar_pso",
    )
    _plot_v5_mco(
        {level: _v5_mco(level) for level in LEVELS},
        "v5_mco_astar_historical",
    )


if __name__ == "__main__":
    main()
