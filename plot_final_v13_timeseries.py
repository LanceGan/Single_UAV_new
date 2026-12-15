#!/usr/bin/env python3
"""Plot final v13 E5 outage, upload and uplink-rate time series."""

from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np

from simulation_protocol import PROTOCOL


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "journal_results" / "e5-final-v13-all-results-v1"
SUMMARY = DATA_DIR / "summary.json"
FIGURE_ROOT = DATA_DIR / "figures" / "final_plot_v1" / "timeseries"
SOURCE_ROOT = DATA_DIR / "source_data" / "final_plot_v1"
QA_ROOT = DATA_DIR / "qa" / "final_plot_v1" / "timeseries"
SKILL_SCRIPTS = Path.home() / ".codex" / "skills" / "nature-figure" / "scripts"

LEVELS = ("low", "medium", "high")
LEVEL_LABELS = {"low": "Low", "medium": "Medium", "high": "High"}
LEVEL_LOAD_MB = {"low": 300.0, "medium": 700.0, "high": 1000.0}
RATE_SMOOTH_WINDOW_S = 5.0
METHODS = (
    "drm_ho",
    "distance_tsp_ca_td3",
    "eega_td3",
    "capud_g2a_tsp_ppo",
    "sa_d3qn",
    "mco_astar_eeap_pso",
)
METHOD_LABELS = {
    "drm_ho": "DRM-HO",
    "distance_tsp_ca_td3": "Distance-TSP + CA-TD3",
    "eega_td3": "EEGA + TD3",
    "capud_g2a_tsp_ppo": "CAPUD + PPO",
    "sa_d3qn": "SA-D3QN",
    "mco_astar_eeap_pso": "MCO-A* + EEAP-PSO",
}
METHOD_BAR_LABELS = {
    "drm_ho": "DRM-HO",
    "distance_tsp_ca_td3": "Distance-TSP\n+ CA-TD3",
    "eega_td3": "EEGA\n+ TD3",
    "capud_g2a_tsp_ppo": "CAPUD\n+ PPO",
    "sa_d3qn": "SA-D3QN",
    "mco_astar_eeap_pso": "MCO-A*\n+ EEAP-PSO",
}
METHOD_COLORS = {
    "drm_ho": "#B33A3A",
    "distance_tsp_ca_td3": "#D28A22",
    "eega_td3": "#2467A8",
    "capud_g2a_tsp_ppo": "#31866D",
    "sa_d3qn": "#A75E87",
    "mco_astar_eeap_pso": "#5B5B5B",
}
METHOD_HATCHES = {
    "drm_ho": "///",
    "distance_tsp_ca_td3": "\\\\\\\\",
    "eega_td3": "..",
    "capud_g2a_tsp_ppo": "++",
    "sa_d3qn": "**",
    "mco_astar_eeap_pso": "xx",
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
        "xtick.labelsize": 5.9,
        "ytick.labelsize": 5.9,
        "axes.spines.right": True,
        "axes.spines.top": True,
        "axes.spines.left": True,
        "axes.spines.bottom": True,
        "axes.linewidth": 0.65,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.major.width": 0.55,
        "ytick.major.width": 0.55,
        "hatch.linewidth": 0.52,
    }
)


def _load_records() -> dict[tuple[str, str], dict]:
    payload = json.loads(SUMMARY.read_text(encoding="utf-8"))
    return {
        (record["method_id"], record["level"]): record
        for record in payload["records"]
    }


def _available(record: dict | None) -> bool:
    return bool(record and record.get("trajectory_available"))


def _cumulative_uploaded_mb(
    pending_mb: np.ndarray,
    time_s: np.ndarray,
    rate_mb_s: np.ndarray,
) -> np.ndarray:
    pending = np.asarray(pending_mb, dtype=float)
    time_s = np.asarray(time_s, dtype=float)
    rate_mb_s = np.asarray(rate_mb_s, dtype=float)
    dt = np.r_[0.0, np.diff(time_s)]
    previous_pending = np.r_[0.0, pending[:-1]]
    uploaded_per_slot = np.minimum(
        np.maximum(previous_pending, 0.0),
        np.maximum(rate_mb_s, 0.0) * dt,
    )
    return np.cumsum(uploaded_per_slot)


def _centered_moving_average(
    values: np.ndarray,
    time_s: np.ndarray,
    window_s: float,
) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    time_s = np.asarray(time_s, dtype=float)
    if len(values) < 3 or len(time_s) < 2:
        return values.copy()
    dt = float(np.median(np.diff(time_s)))
    if dt <= 0.0:
        raise ValueError("time axis must be increasing")
    window = max(1, int(round(float(window_s) / dt)))
    if window % 2 == 0:
        window += 1
    half = window // 2
    padded = np.pad(values, (half, half), mode="edge")
    kernel = np.full(window, 1.0 / window, dtype=float)
    return np.convolve(padded, kernel, mode="valid")


def _load_series(
    records: dict[tuple[str, str], dict],
) -> dict[tuple[str, str], dict[str, np.ndarray]]:
    output = {}
    for method in METHODS:
        for level in LEVELS:
            record = records[(method, level)]
            if not _available(record):
                continue
            path = (
                DATA_DIR / method / level / "trajectory.npz"
            )
            if not path.is_file():
                raise FileNotFoundError(path)
            with np.load(path, allow_pickle=False) as payload:
                times = np.asarray(payload["time_s"], dtype=float)
                current = np.asarray(
                    payload["current_contiguous_outage_s"],
                    dtype=float,
                )
                total = np.asarray(payload["total_outage_s"], dtype=float)
                pending = np.asarray(payload["pending_mb"], dtype=float)
                visited = np.asarray(payload["visited_points"], dtype=int)
                rate = np.asarray(payload["data_rate_mb_s"], dtype=float)
            if not (
                len(times)
                == len(current)
                == len(total)
                == len(pending)
                == len(visited)
                == len(rate)
            ):
                raise ValueError(f"inconsistent trace lengths: {path}")
            if len(times) < 2 or np.any(np.diff(times) <= 0.0):
                raise ValueError(f"non-increasing time axis: {path}")
            output[(method, level)] = {
                "time_s": times,
                "contiguous_outage_s": current,
                "cumulative_outage_s": total,
                "cumulative_upload_mb": _cumulative_uploaded_mb(
                    pending,
                    times,
                    rate,
                ),
                "cumulative_transmission_delay_s": np.concatenate(
                    (
                        np.asarray([0.0], dtype=float),
                        np.cumsum((pending[:-1] > 0.0) * np.diff(times)),
                    )
                ),
                "pending_mb": pending,
                "instantaneous_rate_mb_s": rate,
                "smoothed_instantaneous_rate_mb_s": _centered_moving_average(
                    rate,
                    times,
                    RATE_SMOOTH_WINDOW_S,
                ),
            }
            observed_delay = float(
                output[(method, level)]["cumulative_transmission_delay_s"][-1]
            )
            reported_delay = float(record["transmission_delay_s"])
            if not math.isclose(
                observed_delay,
                reported_delay,
                rel_tol=0.0,
                abs_tol=1e-6,
            ):
                raise ValueError(
                    "transmission-delay reconstruction mismatch for "
                    f"{method}/{level}: {observed_delay} != {reported_delay}"
                )
    return output


def _draw_grid(axis) -> None:
    axis.grid(False)


def _nice_upper(values: list[float], minimum: float) -> float:
    maximum = max([minimum, *values])
    if maximum <= 10.0:
        step = 0.5
    elif maximum <= 30.0:
        step = 5.0
    elif maximum <= 80.0:
        step = 10.0
    elif maximum <= 250.0:
        step = 25.0
    elif maximum <= 1200.0:
        step = 200.0
    else:
        step = 500.0
    return float(math.ceil(maximum / step) * step)


def _compact_data_limits(values: list[float]) -> tuple[float, float]:
    finite = np.asarray(
        [float(value) for value in values if np.isfinite(value)],
        dtype=float,
    )
    if finite.size == 0:
        return 0.0, 1.0
    lower = float(np.min(finite))
    upper = float(np.max(finite))
    span = upper - lower
    if span <= 1e-12:
        span = max(abs(lower) * 0.1, 0.1)
    return (
        max(0.0, lower - 0.1 * span),
        upper + 0.1 * span,
    )


def _padded_upper(
    values: list[float],
    *,
    minimum: float,
    padding_fraction: float = 0.04,
    rounding_step: float = 10.0,
) -> float:
    maximum = max([float(minimum), *values])
    padded = maximum * (1.0 + float(padding_fraction))
    return float(
        math.ceil(padded / float(rounding_step)) * float(rounding_step)
    )


def _label(record: dict, method: str) -> str:
    label = METHOD_LABELS[method]
    if not record["mission_complete"]:
        label += " (unfeasible, x)"
    return label


def _legend_handle(
    record: dict,
    method: str,
    *,
    linewidth: float,
    linestyle: str | tuple = "-",
) -> Line2D:
    unfeasible = not record["mission_complete"]
    return Line2D(
        [],
        [],
        color=METHOD_COLORS[method],
        linewidth=linewidth,
        linestyle=linestyle,
        marker="x" if unfeasible else None,
        markersize=4.8 if unfeasible else 0.0,
        markeredgewidth=1.0 if unfeasible else 0.0,
        label=_label(record, method),
    )


def _time_metrics() -> dict[str, dict[str, str]]:
    return {
        "contiguous_outage": {
            "field": "contiguous_outage_s",
            "ylabel": "Current contiguous outage (s)",
            "title": "Contiguous downlink outage",
            "drawstyle": "steps-post",
            "minimum": 5.0,
        },
        "cumulative_upload": {
            "field": "cumulative_upload_mb",
            "ylabel": "Cumulative transmitted data (MB)",
            "title": "Cumulative uplink data",
            "drawstyle": "default",
            "minimum": 200.0,
        },
        "cumulative_outage": {
            "field": "cumulative_outage_s",
            "ylabel": "Cumulative outage (s)",
            "title": "Cumulative downlink outage",
            "drawstyle": "default",
            "minimum": 20.0,
        },
        "instantaneous_rate": {
            "field": "smoothed_instantaneous_rate_mb_s",
            "ylabel": "Uplink rate (5 s moving average, MB/s)",
            "title": "Uplink rate (5 s moving average)",
            "drawstyle": "default",
            "minimum": 3.0,
        },
    }


def _plot_time_series(
    records: dict[tuple[str, str], dict],
    series: dict[tuple[str, str], dict[str, np.ndarray]],
    level: str,
    metric: str,
) -> Path:
    spec = _time_metrics()[metric]
    field = spec["field"]
    selected = [
        (method, series[(method, level)])
        for method in METHODS
        if (method, level) in series
    ]
    plotted = [
        (method, data)
        for method, data in selected
        if (
            metric != "instantaneous_rate"
            or records[(method, level)]["mission_complete"]
        )
    ]
    all_times = [data["time_s"][-1] for _, data in selected]
    xmax = _nice_upper(all_times, 300.0)
    all_values = [
        float(np.nanmax(data[field]))
        for _, data in plotted
        if data[field].size
    ]
    if metric == "instantaneous_rate":
        ymin, ymax = _compact_data_limits([
            float(value)
            for _, data in plotted
            for value in data[field]
            if np.isfinite(value)
        ])
    else:
        ymin = 0.0
        ymax = 1.08 * _nice_upper(all_values, float(spec["minimum"]))

    figure, axis = plt.subplots(1, 1, figsize=(89 / 25.4, 3.05))
    figure.subplots_adjust(left=0.165, right=0.970, bottom=0.175, top=0.875)
    axis.set_xlim(0.0, xmax)
    axis.set_ylim(ymin, ymax)
    axis.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
    axis.yaxis.set_major_locator(MaxNLocator(nbins=6))
    axis.set_xlabel("Flight time (s)", labelpad=2.0)
    axis.set_ylabel(spec["ylabel"], labelpad=3.0)
    axis.set_title(
        f"{LEVEL_LABELS[level]} load ({LEVEL_LOAD_MB[level]:.0f} MB): "
        f"{spec['title']}",
        pad=4.0,
        fontweight="normal",
    )
    axis.tick_params(axis="x", pad=3.0)
    axis.tick_params(axis="y", pad=3.0)
    _draw_grid(axis)

    handles = []
    for method, data in selected:
        record = records[(method, level)]
        color = METHOD_COLORS[method]
        values = data[field]
        if metric == "instantaneous_rate" and not record["mission_complete"]:
            handles.append(
                _legend_handle(
                    record,
                    method,
                    linewidth=0.0,
                )
            )
            continue
        linewidth = 1.00
        axis.plot(
            data["time_s"],
            values,
            color=color,
            linewidth=linewidth,
            linestyle="-",
            drawstyle=spec["drawstyle"],
            solid_capstyle="round",
            solid_joinstyle="round",
            zorder=3.0,
            rasterized=True,
        )
        handles.append(
            _legend_handle(
                record,
                method,
                linewidth=1.0,
            )
        )
        if not record["mission_complete"]:
            axis.plot(
                data["time_s"][-1],
                values[-1],
                marker="x",
                markersize=5.2,
                markeredgewidth=1.05,
                color="#000000",
                linestyle="none",
                zorder=9,
                rasterized=True,
            )

    if ( "sa_d3qn", level) not in series:
        handles.append(
            Line2D(
                [],
                [],
                color=METHOD_COLORS["sa_d3qn"],
                linewidth=0.8,
                linestyle=(0, (2.0, 2.0)),
                label="SA-D3QN (unavailable)",
            )
        )

    legend = axis.legend(
        handles=handles,
        loc="upper right",
        bbox_to_anchor=(0.988, 0.988),
        borderaxespad=0.0,
        ncol=2,
        prop=FontProperties(family="Times New Roman", size=5.0),
        frameon=True,
        fancybox=False,
        framealpha=0.82,
        facecolor="white",
        edgecolor="#A6A6A6",
        handlelength=1.25,
        handletextpad=0.32,
        columnspacing=0.62,
        borderpad=0.18,
        labelspacing=0.08,
    )
    legend.get_frame().set_linewidth(0.5)
    legend.set_zorder(20)

    FIGURE_ROOT.mkdir(parents=True, exist_ok=True)
    QA_ROOT.mkdir(parents=True, exist_ok=True)
    stem = FIGURE_ROOT / f"e5_{metric}_{level}"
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
        dpi=1200,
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


def _plot_rate_vs_delay(
    records: dict[tuple[str, str], dict],
    series: dict[tuple[str, str], dict[str, np.ndarray]],
    level: str,
) -> Path:
    selected = [
        (method, series[(method, level)])
        for method in METHODS
        if (method, level) in series
    ]
    plotted = [
        (method, data)
        for method, data in selected
        if records[(method, level)]["mission_complete"]
    ]
    delay_max = _padded_upper(
        [
            float(np.nanmax(data["cumulative_transmission_delay_s"]))
            for _, data in plotted
        ],
        minimum=100.0,
        padding_fraction=0.04,
        rounding_step=10.0,
    )
    rate_min, rate_max = _compact_data_limits([
        float(value)
        for _, data in plotted
        for value in data["smoothed_instantaneous_rate_mb_s"]
        if np.isfinite(value)
    ])

    figure, axis = plt.subplots(1, 1, figsize=(89 / 25.4, 3.05))
    figure.subplots_adjust(left=0.165, right=0.970, bottom=0.175, top=0.875)
    axis.set_xlim(0.0, delay_max)
    axis.set_ylim(rate_min, rate_max)
    axis.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
    axis.yaxis.set_major_locator(MaxNLocator(nbins=6))
    axis.set_xlabel("Cumulative transmission delay τ (s)", labelpad=2.0)
    axis.set_ylabel("Uplink rate (5 s moving average, MB/s)", labelpad=3.0)
    axis.set_title(
        f"{LEVEL_LABELS[level]} load ({LEVEL_LOAD_MB[level]:.0f} MB): "
        "Smoothed uplink rate vs transmission delay",
        pad=4.0,
        fontweight="normal",
    )
    axis.tick_params(axis="x", pad=3.0)
    axis.tick_params(axis="y", pad=3.0)
    _draw_grid(axis)

    handles = []
    for method, data in selected:
        record = records[(method, level)]
        if not record["mission_complete"]:
            handles.append(
                _legend_handle(
                    record,
                    method,
                    linewidth=0.0,
                )
            )
            continue
        axis.plot(
            data["cumulative_transmission_delay_s"],
            data["smoothed_instantaneous_rate_mb_s"],
            color=METHOD_COLORS[method],
            linewidth=0.86,
            solid_capstyle="round",
            solid_joinstyle="round",
            zorder=3.0,
            rasterized=True,
        )
        handles.append(
            _legend_handle(
                record,
                method,
                linewidth=0.86,
            )
        )

    legend = axis.legend(
        handles=handles,
        loc="upper right",
        bbox_to_anchor=(0.988, 0.988),
        borderaxespad=0.0,
        ncol=2,
        prop=FontProperties(family="Times New Roman", size=5.0),
        frameon=True,
        fancybox=False,
        framealpha=0.82,
        facecolor="white",
        edgecolor="#A6A6A6",
        handlelength=1.25,
        handletextpad=0.32,
        columnspacing=0.62,
        borderpad=0.18,
        labelspacing=0.08,
    )
    legend.get_frame().set_linewidth(0.5)
    legend.set_zorder(20)

    FIGURE_ROOT.mkdir(parents=True, exist_ok=True)
    QA_ROOT.mkdir(parents=True, exist_ok=True)
    stem = FIGURE_ROOT / f"e5_rate_vs_delay_{level}"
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
        dpi=1200,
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


def _plot_upload_vs_delay(
    records: dict[tuple[str, str], dict],
    series: dict[tuple[str, str], dict[str, np.ndarray]],
    level: str,
) -> Path:
    selected = [
        (method, series[(method, level)])
        for method in METHODS
        if (method, level) in series
    ]
    delay_max = _nice_upper(
        [
            float(np.nanmax(data["cumulative_transmission_delay_s"]))
            for _, data in selected
        ],
        100.0,
    )
    upload_max = _nice_upper(
        [
            float(np.nanmax(data["cumulative_upload_mb"]))
            for _, data in selected
        ],
        200.0,
    )

    figure, axis = plt.subplots(1, 1, figsize=(89 / 25.4, 3.05))
    figure.subplots_adjust(left=0.165, right=0.970, bottom=0.175, top=0.875)
    axis.set_xlim(0.0, delay_max)
    axis.set_ylim(0.0, 1.08 * upload_max)
    axis.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
    axis.yaxis.set_major_locator(MaxNLocator(nbins=6))
    axis.set_xlabel("Cumulative transmission delay τ (s)", labelpad=2.0)
    axis.set_ylabel("Cumulative transmitted data (MB)", labelpad=3.0)
    axis.set_title(
        f"{LEVEL_LABELS[level]} load ({LEVEL_LOAD_MB[level]:.0f} MB): "
        "Cumulative transmitted data vs transmission delay",
        pad=4.0,
        fontweight="normal",
    )
    axis.tick_params(axis="x", pad=3.0)
    axis.tick_params(axis="y", pad=3.0)
    _draw_grid(axis)

    handles = []
    for method, data in selected:
        record = records[(method, level)]
        axis.plot(
            data["cumulative_transmission_delay_s"],
            data["cumulative_upload_mb"],
            color=METHOD_COLORS[method],
            linewidth=1.0,
            drawstyle="steps-post",
            solid_capstyle="round",
            solid_joinstyle="round",
            zorder=3.0,
            rasterized=True,
        )
        handles.append(
            _legend_handle(
                record,
                method,
                linewidth=1.0,
            )
        )
        if not record["mission_complete"]:
            axis.plot(
                data["cumulative_transmission_delay_s"][-1],
                data["cumulative_upload_mb"][-1],
                marker="x",
                markersize=5.2,
                markeredgewidth=1.05,
                color="#000000",
                linestyle="none",
                zorder=9,
                rasterized=True,
            )

    legend = axis.legend(
        handles=handles,
        loc="upper right",
        bbox_to_anchor=(0.988, 0.988),
        borderaxespad=0.0,
        ncol=2,
        prop=FontProperties(family="Times New Roman", size=5.0),
        frameon=True,
        fancybox=False,
        framealpha=0.82,
        facecolor="white",
        edgecolor="#A6A6A6",
        handlelength=1.25,
        handletextpad=0.32,
        columnspacing=0.62,
        borderpad=0.18,
        labelspacing=0.08,
    )
    legend.get_frame().set_linewidth(0.5)
    legend.set_zorder(20)

    FIGURE_ROOT.mkdir(parents=True, exist_ok=True)
    QA_ROOT.mkdir(parents=True, exist_ok=True)
    stem = FIGURE_ROOT / f"e5_cumulative_upload_vs_delay_{level}"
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
        dpi=1200,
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


def _plot_outage_phase(
    records: dict[tuple[str, str], dict],
    series: dict[tuple[str, str], dict[str, np.ndarray]],
    level: str,
) -> Path:
    selected = [
        (method, series[(method, level)])
        for method in METHODS
        if (method, level) in series
    ]
    xmax = _nice_upper(
        [
            float(np.nanmax(data["cumulative_outage_s"]))
            for _, data in selected
        ],
        100.0,
    )
    observed_ymax = max(
        [
            PROTOCOL.outage_budget_s,
            *[
                float(np.nanmax(data["contiguous_outage_s"]))
                for _, data in selected
            ],
        ]
    )
    ymax = _nice_upper(
        [observed_ymax],
        PROTOCOL.outage_budget_s,
    )
    if level == "high":
        ymax = max(ymax, 1.25 * observed_ymax)

    figure, axis = plt.subplots(1, 1, figsize=(89 / 25.4, 3.45))
    figure.subplots_adjust(left=0.175, right=0.970, bottom=0.165, top=0.875)
    axis.set_xlim(0.0, xmax)
    axis.set_ylim(0.0, ymax)
    axis.xaxis.set_major_locator(MaxNLocator(nbins=6, integer=True))
    axis.yaxis.set_major_locator(MaxNLocator(nbins=6))
    axis.set_xlabel("Cumulative outage duration (s)", labelpad=2.0)
    axis.set_ylabel(
        "Current contiguous outage duration (s)",
        labelpad=3.0,
    )
    axis.set_title(
        f"{LEVEL_LABELS[level]} load "
        f"({LEVEL_LOAD_MB[level]:.0f} MB): Outage-phase trajectory",
        pad=4.0,
        fontweight="normal",
    )
    axis.grid(False)

    handles = []
    for method in METHODS:
        if (method, level) not in series:
            continue
        record = records[(method, level)]
        handles.append(
            _legend_handle(
                record,
                method,
                linewidth=0.92,
            )
        )
    handles.append(
        Line2D(
            [],
            [],
            color="#8C8C8C",
            linewidth=0.65,
            linestyle=(0, (3.0, 2.0)),
            label="QoS limit (5 s)",
        )
    )

    # Baselines first, proposed method last, while preserving the legend order.
    plot_order = (*METHODS[1:], METHODS[0])
    for method in plot_order:
        if (method, level) not in series:
            continue
        record = records[(method, level)]
        data = series[(method, level)]
        axis.plot(
            data["cumulative_outage_s"],
            data["contiguous_outage_s"],
            color=METHOD_COLORS[method],
            linewidth=1.00 if method == "drm_ho" else 0.86,
            solid_capstyle="round",
            solid_joinstyle="round",
            zorder=8.0 if method == "drm_ho" else 3.0,
            rasterized=False,
        )
        if not record["mission_complete"]:
            axis.plot(
                data["cumulative_outage_s"][-1],
                data["contiguous_outage_s"][-1],
                marker="x",
                markersize=5.2,
                markeredgewidth=1.05,
                color="#000000",
                linestyle="none",
                zorder=12.0,
            )

    axis.axhline(
        PROTOCOL.outage_budget_s,
        color="#8C8C8C",
        linewidth=0.65,
        linestyle=(0, (3.0, 2.0)),
        zorder=2.0,
    )
    legend = axis.legend(
        handles=handles,
        loc="upper left" if level == "high" else "upper right",
        bbox_to_anchor=(
            (0.012, 0.988)
            if level == "high"
            else (0.988, 0.988)
        ),
        borderaxespad=0.0,
        ncol=2,
        prop=FontProperties(family="Times New Roman", size=5.0),
        frameon=True,
        fancybox=False,
        framealpha=0.84,
        facecolor="white",
        edgecolor="#A6A6A6",
        handlelength=1.30,
        handletextpad=0.32,
        columnspacing=0.62,
        borderpad=0.18,
        labelspacing=0.08,
    )
    legend.get_frame().set_linewidth(0.5)
    legend.set_zorder(20)

    FIGURE_ROOT.mkdir(parents=True, exist_ok=True)
    QA_ROOT.mkdir(parents=True, exist_ok=True)
    stem = FIGURE_ROOT / f"e5_outage_phase_{level}"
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


def _write_sources(
    series: dict[tuple[str, str], dict[str, np.ndarray]],
) -> None:
    SOURCE_ROOT.mkdir(parents=True, exist_ok=True)
    arrays = {}
    rows = []
    for (method, level), data in series.items():
        prefix = f"{method}_{level}"
        for field, values in data.items():
            arrays[f"{prefix}_{field}"] = values
        for index, time_s in enumerate(data["time_s"]):
            rows.append(
                {
                    "method": METHOD_LABELS[method],
                    "level": level,
                    "step": index,
                    "time_s": float(time_s),
                    "contiguous_outage_s": float(
                        data["contiguous_outage_s"][index]
                    ),
                    "cumulative_outage_s": float(
                        data["cumulative_outage_s"][index]
                    ),
                    "cumulative_upload_mb": float(
                        data["cumulative_upload_mb"][index]
                    ),
                    "cumulative_transmission_delay_s": float(
                        data["cumulative_transmission_delay_s"][index]
                    ),
                    "pending_mb": float(data["pending_mb"][index]),
                    "instantaneous_rate_mb_s": float(
                        data["instantaneous_rate_mb_s"][index]
                    ),
                    "smoothed_instantaneous_rate_mb_s": float(
                        data["smoothed_instantaneous_rate_mb_s"][index]
                    ),
                }
            )
    np.savez_compressed(SOURCE_ROOT / "e5_timeseries_source.npz", **arrays)
    with (SOURCE_ROOT / "e5_timeseries_source.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    records = _load_records()
    series = _load_series(records)
    _write_sources(series)
    figures = []
    for level in LEVELS:
        stem = _plot_rate_vs_delay(records, series, level)
        figures.append(
            {
                "kind": "rate_vs_delay",
                "level": level,
                "x": "cumulative transmission delay (s)",
                "y": "real-time uplink rate (MB/s)",
                "stem": str(stem.resolve()),
            }
        )
        stem = _plot_upload_vs_delay(records, series, level)
        figures.append(
            {
                "kind": "cumulative_upload_vs_delay",
                "level": level,
                "x": "cumulative transmission delay (s)",
                "y": "cumulative transmitted data (MB)",
                "stem": str(stem.resolve()),
            }
        )
        stem = _plot_outage_phase(records, series, level)
        figures.append(
            {
                "kind": "outage_phase",
                "level": level,
                "x": "cumulative outage duration (s)",
                "y": "current contiguous outage duration (s)",
                "stem": str(stem.resolve()),
            }
        )
        for metric in _time_metrics():
            stem = _plot_time_series(records, series, level, metric)
            figures.append(
                {
                    "kind": "time_series",
                    "level": level,
                    "metric": metric,
                    "stem": str(stem.resolve()),
                }
            )
    manifest = {
        "schema_version": 1,
        "source_summary": str(SUMMARY.resolve()),
        "source_data_csv": str(
            (SOURCE_ROOT / "e5_timeseries_source.csv").resolve()
        ),
        "definitions": {
            "contiguous_outage": (
                "current_contiguous_outage_s from the deterministic eval-best "
                "replay"
            ),
            "cumulative_outage": "total_outage_s from the replay",
            "cumulative_upload": (
                "cumulative transmitted data over completed inspection "
                "segments, computed from segment_initial_pending-pending_mb"
            ),
            "cumulative_upload_vs_delay": (
                "cumulative transmitted data versus cumulative upload-slot "
                "delay"
            ),
            "outage_phase": (
                "current_contiguous_outage_s versus total_outage_s at each "
                "0.1 s replay sample"
            ),
            "instantaneous_rate": "data_rate_mb_s at each 0.1 s sample",
            "smoothed_rate": (
                "centered moving average of instantaneous rate using a "
                "5 s window"
            ),
            "cumulative_transmission_delay": (
                "time integral of the indicator pending_mb > 0; its final "
                "value is asserted against summary.json transmission_delay_s"
            ),
        },
        "figures": figures,
        "unfeasible": [
            {
                "method": records[(method, level)]["method"],
                "method_id": method,
                "level": level,
                "legend_marker": "x",
            }
            for method in METHODS
            for level in LEVELS
            if not records[(method, level)]["mission_complete"]
        ],
    }
    (SOURCE_ROOT / "e5_timeseries_plot_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
