#!/usr/bin/env python3
"""Overlay Communication-oriented TSP trajectories for all payload levels."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.patheffects as path_effects
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from journal.final_radio_maps import FinalRadioMaps
from plot_e5_mac_eval_best import _style
from simulation_protocol import PROTOCOL

try:
    from audit_panel_alignment import require_matplotlib_panel_alignment
except ImportError:  # pragma: no cover - supplied through the figure skill
    require_matplotlib_panel_alignment = None


ROOT = Path(__file__).resolve().parent
DATA_DIR = (
    ROOT
    / "journal_results"
    / "e5-official-v3-repair-formal"
    / "mac"
    / "analysis"
    / "eval_best_trajectories"
)
OUTPUT_STEM = DATA_DIR / "communication_load_trajectories_comparison"
SUMMARY_PATH = DATA_DIR / "eval_best_summary.json"

LOADS = (
    ("low", "Low load (450 MB)", "#1E6F82"),
    ("medium", "Medium load (900 MB)", "#C9821A"),
    ("high", "High load (1500 MB)", "#A3425B"),
)
LEGEND_MASK = (1320.0, 1400.0, 2000.0, 2000.0)


def _load_inputs():
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    metrics = {
        item["level"]: item
        for item in summary["records"]
        if item["pipeline_id"] == "communication_tsp_ca_td3"
    }
    traces = {}
    for level, _label, _color in LOADS:
        path = DATA_DIR / f"communication_{level}_eval_best_data.npz"
        with np.load(path) as payload:
            traces[level] = {
                key: np.asarray(payload[key])
                for key in payload.files
            }
    return metrics, traces


def _plot_radio_map(axis, *, x_grid, y_grid, values, title, colorbar_label):
    mesh = axis.pcolormesh(
        x_grid,
        y_grid,
        values,
        shading="auto",
        cmap="viridis",
        rasterized=True,
    )
    axis.set_xlim(0, PROTOCOL.world_length)
    axis.set_ylim(0, PROTOCOL.world_length)
    axis.set_xticks([0, 500, 1000, 1500, 2000])
    axis.set_yticks([0, 500, 1000, 1500, 2000])
    axis.set_xlabel("X (m)")
    axis.set_ylabel("Y (m)")
    axis.set_aspect("equal")
    axis.set_title(title, loc="left", pad=3)
    return mesh


def _panel_label(axis, label):
    axis.annotate(
        label,
        xy=(0.0, 1.0),
        xycoords="axes fraction",
        xytext=(-12.0, 5.0),
        textcoords="offset points",
        ha="right",
        va="bottom",
        fontsize=8.0,
        fontweight="bold",
        color="#202020",
    )


def _add_internal_legend(axis):
    handles = [
        Line2D(
            [0],
            [0],
            color=color,
            linewidth=1.6,
            label=label,
        )
        for _level, label, color in LOADS
    ]
    handles.extend(
        [
            Line2D(
                [0],
                [0],
                marker="^",
                linestyle="none",
                markersize=4.0,
                markerfacecolor="#202020",
                markeredgecolor="white",
                markeredgewidth=0.4,
                label="Inspection",
            ),
            Line2D(
                [0],
                [0],
                marker="o",
                linestyle="none",
                markersize=4.2,
                markerfacecolor="#D94B3D",
                markeredgecolor="white",
                markeredgewidth=0.4,
                label="Start",
            ),
            Line2D(
                [0],
                [0],
                marker="o",
                linestyle="none",
                markersize=4.2,
                markerfacecolor="#E39A35",
                markeredgecolor="white",
                markeredgewidth=0.4,
                label="End",
            ),
        ]
    )
    legend = axis.legend(
        handles=handles,
        loc="upper right",
        frameon=True,
        framealpha=1.0,
        facecolor="white",
        fancybox=False,
        edgecolor="#4A4A4A",
        borderpad=0.45,
        handlelength=2.0,
        labelspacing=0.32,
        fontsize=5.2,
    )
    legend.set_zorder(20)


def _plot_outside_legend(axis, positions, *, color):
    x_min, y_min, x_max, y_max = LEGEND_MASK
    x = np.asarray(positions[:, 0], dtype=float)
    y = np.asarray(positions[:, 1], dtype=float)
    visible = ~(
        (x >= x_min)
        & (x <= x_max)
        & (y >= y_min)
        & (y <= y_max)
    )
    start = None
    for index, is_visible in enumerate(visible):
        if is_visible and start is None:
            start = index
        if start is not None and (not is_visible or index == len(visible) - 1):
            stop = index if not is_visible else index + 1
            if stop - start >= 2:
                axis.plot(
                    x[start:stop],
                    y[start:stop],
                    color="#202020",
                    linewidth=2.4,
                    alpha=0.18,
                    zorder=3,
                )
                axis.plot(
                    x[start:stop],
                    y[start:stop],
                    color=color,
                    linewidth=1.45,
                    alpha=0.96,
                    zorder=4,
                )
            start = None


def _render():
    if require_matplotlib_panel_alignment is None:
        raise RuntimeError("nature-figure panel alignment helper is unavailable")
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [
                "Arial",
                "Helvetica",
                "Liberation Sans",
                "DejaVu Sans",
            ],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 7.0,
        }
    )
    metrics, traces = _load_inputs()
    maps = FinalRadioMaps(PROTOCOL.map_directory)
    users = np.asarray(PROTOCOL.inspection_xy_m, dtype=float)
    coverage = 1.0 - np.asarray(maps.g2a_outage_probability_grid)
    snr = np.asarray(maps.a2g_mean_snr_db_grid)

    _style()
    figure, axes = plt.subplots(
        1,
        2,
        figsize=(7.2, 3.6),
        constrained_layout=True,
    )
    coverage_mesh = _plot_radio_map(
        axes[0],
        x_grid=maps.x_m,
        y_grid=maps.y_m,
        values=coverage,
        title="G2A coverage probability",
        colorbar_label="Coverage probability",
    )
    snr_mesh = _plot_radio_map(
        axes[1],
        x_grid=maps.x_m,
        y_grid=maps.y_m,
        values=snr,
        title="A2G mean SNR",
        colorbar_label="Mean SNR (dB)",
    )

    for level, _label, color in LOADS:
        positions = np.asarray(traces[level]["positions"], dtype=float) * 100.0
        for axis in axes:
            _plot_outside_legend(
                axis,
                positions,
                color=color,
            )

    for axis in axes:
        x_min, y_min, x_max, y_max = LEGEND_MASK
        user_visible = ~(
            (users[:, 0] >= x_min)
            & (users[:, 0] <= x_max)
            & (users[:, 1] >= y_min)
            & (users[:, 1] <= y_max)
        )
        axis.scatter(
            users[user_visible, 0],
            users[user_visible, 1],
            marker="^",
            s=25,
            color="#202020",
            edgecolor="white",
            linewidth=0.45,
            zorder=7,
        )
        axis.scatter(
            *PROTOCOL.start_xy_m,
            marker="o",
            s=35,
            color="#D94B3D",
            edgecolor="white",
            linewidth=0.55,
            zorder=8,
        )
        axis.scatter(
            *PROTOCOL.end_xy_m,
            marker="o",
            s=37,
            color="#E39A35",
            edgecolor="white",
            linewidth=0.55,
            zorder=8,
        )
        for node_index, point in enumerate(users, start=1):
            if not user_visible[node_index - 1]:
                continue
            axis.annotate(
                str(node_index),
                point,
                xytext=(3, 4),
                textcoords="offset points",
                color="white",
                fontsize=5.6,
                fontweight="bold",
                path_effects=[
                    path_effects.withStroke(
                        linewidth=1.0,
                        foreground="#202020",
                    )
                ],
                zorder=9,
            )
        _add_internal_legend(axis)

    coverage_bar = figure.colorbar(
        coverage_mesh,
        ax=axes[0],
        fraction=0.046,
        pad=0.025,
    )
    coverage_bar.set_label("Coverage probability")
    snr_bar = figure.colorbar(
        snr_mesh,
        ax=axes[1],
        fraction=0.046,
        pad=0.025,
    )
    snr_bar.set_label("Mean SNR (dB)")
    _panel_label(axes[0], "a")
    _panel_label(axes[1], "b")
    figure.suptitle(
        "Communication-oriented TSP + CA-TD3 | "
        "Low / Medium / High trajectory comparison",
        fontsize=7.4,
    )

    figure.canvas.draw()
    require_matplotlib_panel_alignment(
        figure,
        json_out=OUTPUT_STEM.with_suffix(".alignment.json"),
        overlay_svg=OUTPUT_STEM.with_suffix(".alignment.svg"),
        tolerance_pt=1.5,
        gutter_tolerance_pt=1.5,
        require_panel_labels=True,
        exclude_axes=[coverage_bar.ax, snr_bar.ax],
        strict=True,
    )
    for suffix in (".pdf", ".svg"):
        figure.savefig(
            OUTPUT_STEM.with_suffix(suffix),
            bbox_inches=None,
            metadata={"Title": OUTPUT_STEM.name},
        )
    figure.savefig(
        OUTPUT_STEM.with_suffix(".png"),
        dpi=600,
        bbox_inches=None,
    )
    figure.savefig(
        OUTPUT_STEM.with_suffix(".tiff"),
        dpi=600,
        bbox_inches=None,
    )
    plt.close(figure)

    arrays = {
        f"{level}_positions_km": np.asarray(
            traces[level]["positions"],
            dtype=float,
        )
        for level, _label, _color in LOADS
    }
    for level, _label, _color in LOADS:
        arrays[f"{level}_time_s"] = np.asarray(
            traces[level]["time_s"],
            dtype=float,
        )
    np.savez_compressed(
        OUTPUT_STEM.with_name(f"{OUTPUT_STEM.name}_data.npz"),
        **arrays,
    )
    comparison = {
        "schema": "communication-load-trajectory-comparison-v1",
        "protocol_version": PROTOCOL.version,
        "figure_pdf": str(OUTPUT_STEM.with_suffix(".pdf").resolve()),
        "series": [
            {
                "level": level,
                "best_episode": metrics[level]["best_episode"],
                "task_time_s": metrics[level]["task_time_s"],
                "transmission_delay_s": metrics[level][
                    "transmission_delay_s"
                ],
                "objective_s": metrics[level]["objective_s"],
                "qos_feasible": metrics[level]["qos_feasible"],
                "inspection_order": metrics[level]["inspection_order"],
            }
            for level, _label, _color in LOADS
        ],
    }
    OUTPUT_STEM.with_suffix(".json").write_text(
        json.dumps(comparison, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(comparison, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    _render()
