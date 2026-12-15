#!/usr/bin/env python3
"""Plot final v13 E5 trajectories on the G2A and A2G radio maps."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
import numpy as np

from journal.final_radio_maps import FinalRadioMaps
from simulation_protocol import PROTOCOL
from trajectory_legend import (
    align_colorbar_to_axis,
    simplify_colorbar_ticks,
)


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "journal_results" / "e5-final-v13-all-results-v1"
SUMMARY = DATA_DIR / "summary.json"
FIGURE_ROOT = DATA_DIR / "figures" / "final_plot_v1" / "trajectories"
SOURCE_ROOT = DATA_DIR / "source_data" / "final_plot_v1"
QA_ROOT = DATA_DIR / "qa" / "final_plot_v1" / "trajectories"
SKILL_SCRIPTS = Path.home() / ".codex" / "skills" / "nature-figure" / "scripts"

LEVELS = ("low", "medium", "high")
LEVEL_LABELS = {"low": "Low", "medium": "Medium", "high": "High"}
LEVEL_COLORS = {
    "low": "#202020",
    "medium": "#C2185B",
    "high": "#1565C0",
}
LEVEL_DISPLAY = {
    "low": "Iˡᵒʷ",
    "medium": "Iᵐᵉᵈⁱᵘᵐ",
    "high": "Iʰⁱᵍʰ",
}
METHOD_IDS = (
    "drm_ho",
    "distance_tsp_ca_td3",
    "eega_td3",
    "capud_g2a_tsp_ppo",
    "sa_d3qn",
    "mco_astar_eeap_pso",
)
METHOD_DISPLAY = {
    "drm_ho": "DRM-HO",
    "distance_tsp_ca_td3": "Distance-TSP + CA-TD3",
    "eega_td3": "EEGA + TD3",
    "capud_g2a_tsp_ppo": "CAPUD + PPO",
    "sa_d3qn": "SA-D3QN",
    "mco_astar_eeap_pso": "MCO-A* + EEAP-PSO",
}
BACKGROUNDS = (
    ("g2a", "G2A coverage probability"),
    ("a2g", "A2G mean SNR (dB)"),
)

mpl.rcParams.update(
    {
        "font.family": ["Times New Roman", "Times", "DejaVu Serif"],
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.size": 7.0,
        "axes.labelsize": 6.6,
        "axes.titlesize": 7.2,
        "xtick.labelsize": 6.0,
        "ytick.labelsize": 6.0,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": 0.65,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.major.width": 0.55,
        "ytick.major.width": 0.55,
        "legend.frameon": True,
    }
)


def _load_records() -> dict[str, dict[str, dict]]:
    payload = json.loads(SUMMARY.read_text(encoding="utf-8"))
    grouped: dict[str, dict[str, dict]] = {
        method: {} for method in METHOD_IDS
    }
    for record in payload["records"]:
        grouped.setdefault(record["method_id"], {})[record["level"]] = record
    return grouped


def _positions(path: str) -> np.ndarray:
    with np.load(path, allow_pickle=False) as payload:
        if "positions" in payload.files:
            positions = np.asarray(payload["positions"], dtype=float)
        else:
            positions = (
                np.asarray(payload["positions_world"], dtype=float) * 100.0
            )
    if positions.ndim != 2 or positions.shape[1] < 2 or not len(positions):
        raise ValueError(f"invalid trajectory positions: {path}")
    positions = positions[:, :2]
    if float(np.nanmax(np.abs(positions))) <= 30.0:
        positions = positions * 100.0
    return positions


def _trajectory_record(record: dict | None) -> bool:
    return bool(
        record
        and record.get("trajectory_available")
        and (DATA_DIR / record["method_id"] / record["level"] / "trajectory.npz").is_file()
    )


def _line_label(record: dict | None) -> str:
    if record is None:
        return "unavailable"
    if not record.get("trajectory_available", False):
        return "trajectory unavailable"
    if not record.get("mission_complete", False):
        return "unfeasible"
    return ""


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
    segments = []
    for value in ticks:
        segments.append([(value, 0.0), (value, float(PROTOCOL.area_m))])
        segments.append([(0.0, value), (float(PROTOCOL.area_m), value)])
    axis.add_collection(
        LineCollection(
            segments,
            colors="#F2F2F2",
            linewidths=0.32,
            alpha=0.72,
            zorder=0.8,
            rasterized=True,
        )
    )
    axis.set_axisbelow(True)


def _draw_background(axis, maps: FinalRadioMaps, kind: str):
    if kind == "g2a":
        data = maps.g2a_coverage_probability_grid
        label = "Coverage probability"
        vmin, vmax = 0.0, 1.0
        tick_format = "%.1f"
    elif kind == "a2g":
        data = maps.a2g_mean_snr_db_grid
        label = "Mean SNR (dB)"
        vmin = float(np.nanmin(data))
        vmax = float(np.nanmax(data))
        tick_format = "%.0f"
    else:
        raise ValueError(kind)
    mesh = axis.imshow(
        data,
        cmap="viridis",
        vmin=vmin,
        vmax=vmax,
        extent=(
            float(maps.x_m[0]),
            float(maps.x_m[-1]),
            float(maps.y_m[0]),
            float(maps.y_m[-1]),
        ),
        origin="lower",
        interpolation="bilinear",
        aspect="equal",
        rasterized=True,
        zorder=0,
    )
    return mesh, label, tick_format


def _draw_landmarks(axis) -> None:
    nodes = np.asarray(PROTOCOL.inspection_xy_m, dtype=float)
    start = np.asarray(PROTOCOL.start_xy_m, dtype=float)
    end = np.asarray(PROTOCOL.end_xy_m, dtype=float)
    axis.scatter(
        nodes[:, 0],
        nodes[:, 1],
        marker="^",
        s=30,
        facecolor="#F5F5F5",
        edgecolor="#303030",
        linewidth=0.60,
        zorder=8,
        rasterized=True,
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
        rasterized=True,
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
        rasterized=True,
    )


def _draw_trajectories(axis, records: dict[str, dict]) -> None:
    for level_index, level in enumerate(LEVELS):
        record = records.get(level)
        if not _trajectory_record(record):
            continue
        path = DATA_DIR / record["method_id"] / level / "trajectory.npz"
        positions = _positions(str(path))
        axis.plot(
            positions[:, 0],
            positions[:, 1],
            color=LEVEL_COLORS[level],
            linewidth=1.20,
            solid_capstyle="round",
            solid_joinstyle="round",
            zorder=3.5 + level_index,
            rasterized=True,
        )
        if not record["mission_complete"]:
            axis.plot(
                positions[-1, 0],
                positions[-1, 1],
                marker="x",
                markersize=5.6,
                markeredgewidth=1.15,
                color="#000000",
                linestyle="none",
                zorder=12,
                rasterized=True,
            )


def _legend_handles(records: dict[str, dict]) -> list[Line2D]:
    handles = [
        Line2D(
            [],
            [],
            marker="o",
            linestyle="none",
            markersize=4.0,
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
            markersize=4.0,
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
            markersize=3.7,
            markerfacecolor="#F57C00",
            markeredgecolor="white",
            markeredgewidth=0.5,
            label="End",
        ),
    ]
    for level in LEVELS:
        record = records.get(level)
        suffix = _line_label(record)
        label = LEVEL_DISPLAY[level]
        if suffix:
            label += f" ({suffix})"
        handles.append(
            Line2D(
                [],
                [],
                color=LEVEL_COLORS[level],
                linewidth=1.20,
                linestyle="-",
                label=label,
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
    legend = axis.legend(
        handles=proxies,
        loc="upper right",
        bbox_to_anchor=(0.986, 0.975),
        bbox_transform=axis.transAxes,
        borderaxespad=0.0,
        ncol=2,
        # DejaVu Serif includes the Unicode superscript letters used for
        # I^low / I^medium / I^high; Times New Roman lacks U+2071 (superscript
        # i), so using it here would produce a missing-glyph box.
        prop=FontProperties(family="DejaVu Serif", size=5.25),
        frameon=True,
        fancybox=False,
        framealpha=0.80,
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
    return legend


def _method_note(axis, method: str, records: dict[str, dict]) -> None:
    if method == "mco_astar_eeap_pso" and not any(
        _trajectory_record(records.get(level))
        for level in LEVELS
    ):
        axis.text(
            0.5,
            0.50,
            "Strict MCO-A*\nno complete trajectory available\nfor Low / Medium / High",
            transform=axis.transAxes,
            ha="center",
            va="center",
            fontsize=6.2,
            color="#303030",
            bbox={
                "boxstyle": "round,pad=0.32",
                "facecolor": "white",
                "edgecolor": "#A6A6A6",
                "linewidth": 0.5,
                "alpha": 0.86,
            },
            zorder=15,
        )
        return
    missing = [
        LEVEL_LABELS[level]
        for level in LEVELS
        if not _trajectory_record(records.get(level))
    ]
    if missing:
        axis.text(
            0.985,
            0.030,
            "Trajectory unavailable: " + ", ".join(missing),
            transform=axis.transAxes,
            ha="right",
            va="bottom",
            fontsize=5.5,
            color="#404040",
            bbox={
                "boxstyle": "round,pad=0.18",
                "facecolor": "white",
                "edgecolor": "#BFBFBF",
                "linewidth": 0.4,
                "alpha": 0.80,
            },
            zorder=16,
        )


def _plot_one(
    maps: FinalRadioMaps,
    method: str,
    records: dict[str, dict],
    background: str,
) -> Path:
    figure = plt.figure(figsize=(89 / 25.4, 2.95))
    axis = figure.add_axes((0.135, 0.140, 0.660, 0.780))
    mesh, color_label, tick_format = _draw_background(
        axis,
        maps,
        background,
    )
    _style_axis(axis, METHOD_DISPLAY[method])
    handles = _legend_handles(records)
    _draw_landmarks(axis)
    _draw_trajectories(axis, records)
    _add_legend(axis, handles)
    _method_note(axis, method, records)

    color_axis = figure.add_axes((0.835, 0.140, 0.026, 0.780))
    colorbar = figure.colorbar(mesh, cax=color_axis)
    colorbar.set_label(color_label, fontsize=6.2, labelpad=3.0)
    simplify_colorbar_ticks(colorbar, format_string=tick_format, nbins=6)
    colorbar.ax.tick_params(labelsize=5.7, width=0.5, length=2.2)
    align_colorbar_to_axis(axis, color_axis)

    FIGURE_ROOT.mkdir(parents=True, exist_ok=True)
    QA_ROOT.mkdir(parents=True, exist_ok=True)
    stem = FIGURE_ROOT / f"e5_trajectory_{method}_{background}"
    sys.path.insert(0, str(SKILL_SCRIPTS))
    from audit_panel_alignment import require_matplotlib_panel_alignment

    qa_stem = QA_ROOT / stem.name
    figure.canvas.draw()
    require_matplotlib_panel_alignment(
        figure,
        axes=[axis],
        panel_ids=["a"],
        exclude_axes=[color_axis],
        json_out=qa_stem.with_suffix(".alignment.json"),
        overlay_svg=qa_stem.with_suffix(".alignment.svg"),
        require_panel_labels=False,
        strict=True,
    )
    figure.savefig(stem.with_suffix(".pdf"), dpi=1200, bbox_inches=None)
    figure.savefig(stem.with_suffix(".svg"), dpi=1200, bbox_inches=None)
    figure.savefig(stem.with_suffix(".png"), dpi=600, bbox_inches=None)
    figure.savefig(
        stem.with_suffix(".tiff"),
        dpi=600,
        bbox_inches=None,
        pil_kwargs={"compression": "tiff_lzw"},
    )
    plt.close(figure)
    return stem


def _write_source(records: dict[str, dict[str, dict]]) -> None:
    SOURCE_ROOT.mkdir(parents=True, exist_ok=True)
    rows = []
    arrays = {}
    for method in METHOD_IDS:
        for level in LEVELS:
            record = records.get(method, {}).get(level)
            if not _trajectory_record(record):
                continue
            path = DATA_DIR / method / level / "trajectory.npz"
            positions = _positions(str(path))
            with np.load(path, allow_pickle=False) as payload:
                times = np.asarray(payload["time_s"], dtype=float)
            prefix = f"{method}_{level}"
            arrays[f"{prefix}_positions_m"] = positions
            arrays[f"{prefix}_time_s"] = times
            for step, (position, time_s) in enumerate(zip(positions, times)):
                rows.append(
                    {
                        "method": METHOD_DISPLAY[method],
                        "level": level,
                        "step": step,
                        "time_s": float(time_s),
                        "x_m": float(position[0]),
                        "y_m": float(position[1]),
                    }
                )
    np.savez_compressed(
        SOURCE_ROOT / "e5_trajectory_source_data.npz",
        **arrays,
    )
    with (SOURCE_ROOT / "e5_trajectory_source_data.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=METHOD_IDS,
        default=METHOD_IDS,
    )
    args = parser.parse_args()
    records = _load_records()
    maps = FinalRadioMaps(PROTOCOL.map_directory)
    FIGURE_ROOT.mkdir(parents=True, exist_ok=True)
    QA_ROOT.mkdir(parents=True, exist_ok=True)
    _write_source(records)
    figures = []
    for method in args.methods:
        for background, label in BACKGROUNDS:
            stem = _plot_one(
                maps,
                method,
                records.get(method, {}),
                background,
            )
            figures.append(
                {
                    "method_id": method,
                    "method": METHOD_DISPLAY[method],
                    "background": background,
                    "background_label": label,
                    "stem": str(stem.resolve()),
                    "available_levels": [
                        level
                        for level in LEVELS
                        if _trajectory_record(records.get(method, {}).get(level))
                    ],
                    "unavailable_levels": [
                        level
                        for level in LEVELS
                        if not _trajectory_record(
                            records.get(method, {}).get(level)
                        )
                    ],
                }
            )
    manifest = {
        "schema_version": 1,
        "source_summary": str(SUMMARY.resolve()),
        "source_data_csv": str(
            (
                SOURCE_ROOT / "e5_trajectory_source_data.csv"
            ).resolve()
        ),
        "map_directory": str(Path(PROTOCOL.map_directory).resolve()),
        "backgrounds": {
            "g2a": "G2A coverage probability",
            "a2g": "A2G mean SNR in dB",
        },
        "mco_policy": (
            "MCO-A* uses the source paper-average edge-risk model on a 10 m "
            "eight-neighbour search lattice with a 0.5 s outage bucket and "
            "physical-distance A* cost. World replay retains the final 0.1 s "
            "continuous-outage ledger and carried pending uploads."
        ),
        "figures": figures,
    }
    (SOURCE_ROOT / "e5_trajectory_plot_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
