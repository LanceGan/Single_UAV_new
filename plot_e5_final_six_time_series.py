#!/usr/bin/env python3
"""Plot downlink contiguous outage and uplink rate for six E5 algorithms."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
import numpy as np

from evaluation_protocol import data_rate_mb_s
from journal.final_radio_maps import FinalRadioMaps
from simulation_protocol import PROTOCOL


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "journal_results" / "e5-final-six-algorithm-results-v1"
SUMMARY = DATA_DIR / "summary.json"
FIGURE_DIR = DATA_DIR / "figures" / "time_series"
QA_DIR = DATA_DIR / "qa" / "time_series"

LEVELS = ("low", "medium", "high")
METHODS = (
    "drm_ho",
    "distance_tsp_ca_td3",
    "mco_astar_eeap_pso",
    "eega_td3",
    "capud_g2a_tsp_ppo",
    "sa_d3qn",
)
METHOD_SHORT = {
    "drm_ho": "DRM-HO",
    "distance_tsp_ca_td3": "Distance",
    "mco_astar_eeap_pso": "MCO-A*",
    "eega_td3": "EEGA",
    "capud_g2a_tsp_ppo": "CAPUD",
    "sa_d3qn": "SA-D3QN",
}
METHOD_COLORS = {
    "drm_ho": "#B33A3A",
    "distance_tsp_ca_td3": "#D28A22",
    "mco_astar_eeap_pso": "#4B5563",
    "eega_td3": "#2467A8",
    "capud_g2a_tsp_ppo": "#31866D",
    "sa_d3qn": "#A75E87",
}
LOAD_TITLE = {"low": "Low load · 300 MB", "medium": "Medium load · 700 MB", "high": "High load · 1000 MB"}
OUTAGE_LIMIT = {"low": 20.0, "medium": 30.0, "high": 40.0}
OUTAGE_TICKS = {
    "low": [0.0, 5.0, 10.0, 15.0, 20.0],
    "medium": [0.0, 10.0, 20.0, 30.0],
    "high": [0.0, 10.0, 20.0, 30.0, 40.0],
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
        "axes.titlesize": 7.6,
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


def _read_summary() -> dict[str, dict[str, dict]]:
    payload = json.loads(SUMMARY.read_text(encoding="utf-8"))
    grouped = {method: {} for method in METHODS}
    for record in payload["records"]:
        grouped[record["method_id"]][record["level"]] = record
    return grouped


def _load_series(record: dict, radio_maps: FinalRadioMaps) -> dict[str, np.ndarray]:
    with np.load(record["trajectory_path"], allow_pickle=False) as payload:
        times = np.asarray(payload["time_s"], dtype=float)
        if record["method_id"] == "mco_astar_eeap_pso":
            positions = np.asarray(payload["positions_world"], dtype=float) * 100.0
            outage = np.asarray(
                payload["current_continuous_outage_s"],
                dtype=float,
            )
            snr_db = np.asarray(
                [radio_maps.a2g_mean_snr_db(point) for point in positions],
                dtype=float,
            )
            rate = np.asarray(
                [
                    data_rate_mb_s(value, PROTOCOL.bandwidth_mhz)
                    for value in snr_db
                ],
                dtype=float,
            )
        else:
            positions = np.asarray(payload["positions"], dtype=float) * 100.0
            outage = np.asarray(
                payload["current_contiguous_outage_s"],
                dtype=float,
            )
            rate = np.asarray(payload["data_rate_mb_s"], dtype=float)
    if len(times) != len(positions) or len(times) != len(outage) or len(times) != len(rate):
        raise ValueError(f"inconsistent series length in {record['trajectory_path']}")
    if np.any(np.diff(times) < -1e-12):
        raise ValueError(f"non-monotone flight time in {record['trajectory_path']}")
    return {
        "time_s": times,
        "outage_s": outage,
        "rate_mb_s": rate,
        "positions_m": positions,
    }


def _legend_label(record: dict) -> str:
    label = METHOD_SHORT[record["method_id"]]
    if not record["mission_complete"]:
        label += " (unfeasible)"
    return label


def _draw_grid(axis) -> None:
    x_values = (0.0, 250.0, 500.0, 750.0, 1000.0)
    y_values = axis.get_yticks()
    segments = [
        [(value, axis.get_ylim()[0]), (value, axis.get_ylim()[1])]
        for value in x_values
    ]
    segments.extend(
        [(axis.get_xlim()[0], value), (axis.get_xlim()[1], value)]
        for value in y_values
    )
    axis.add_collection(
        LineCollection(
            segments,
            colors="#D8D8D8",
            linewidths=0.35,
            alpha=0.65,
            zorder=0.5,
            rasterized=True,
        )
    )


def _plot_metric(
    grouped: dict[str, dict[str, dict]],
    series: dict[str, dict[str, dict[str, np.ndarray]]],
    level: str,
    metric: str,
) -> Path:
    if metric == "outage":
        ylabel = "Downlink contiguous outage duration (s)"
        title = f"{LOAD_TITLE[level]} · Downlink outage"
    elif metric == "rate":
        ylabel = "Uplink transmission rate (MB/s)"
        title = f"{LOAD_TITLE[level]} · Uplink rate"
    else:
        raise ValueError(metric)

    figure, axis = plt.subplots(1, 1, figsize=(89 / 25.4, 3.05))
    figure.subplots_adjust(left=0.17, right=0.95, bottom=0.17, top=0.88)
    axis.set_xlim(0.0, 1000.0)
    axis.set_xticks([0.0, 250.0, 500.0, 750.0, 1000.0])
    if metric == "outage":
        axis.set_ylim(0.0, OUTAGE_LIMIT[level])
        axis.set_yticks(OUTAGE_TICKS[level])
    else:
        axis.set_ylim(0.0, 4.2)
        axis.set_yticks([0.0, 1.0, 2.0, 3.0, 4.0])
    axis.set_xlabel("Flight time (s)", labelpad=2.0)
    axis.set_ylabel(ylabel, labelpad=3.0)
    axis.set_title(title, pad=4.0, fontweight="normal")
    axis.grid(False)
    _draw_grid(axis)

    handles = []
    for method in METHODS:
        record = grouped[method][level]
        data = series[method][level]
        color = METHOD_COLORS[method]
        linewidth = 1.0 if metric == "outage" else 0.8
        values = data["outage_s"] if metric == "outage" else data["rate_mb_s"]
        line, = axis.plot(
            data["time_s"],
            values,
            color=color,
            linewidth=linewidth,
            linestyle="--" if method == "mco_astar_eeap_pso" else "-",
            drawstyle="steps-post" if metric == "outage" else "default",
            solid_capstyle="round",
            solid_joinstyle="round",
            rasterized=True,
            zorder=3.5,
        )
        handles.append(
            Line2D(
                [],
                [],
                color=color,
                linewidth=linewidth,
                linestyle=line.get_linestyle(),
                label=_legend_label(record),
            )
        )
        if not record["mission_complete"]:
            axis.plot(
                data["time_s"][-1],
                values[-1],
                marker="x",
                markersize=5.0,
                markeredgewidth=1.1,
                color="#000000",
                linestyle="none",
                zorder=8,
                rasterized=True,
            )

    legend = axis.legend(
        handles=handles,
        loc="upper right",
        bbox_to_anchor=(0.992, 0.985),
        borderaxespad=0.0,
        ncol=2,
        prop=FontProperties(
            family="Times New Roman",
            size=5.0,
        ),
        frameon=True,
        fancybox=False,
        framealpha=0.75,
        facecolor="white",
        edgecolor="#A6A6A6",
        handlelength=1.4,
        handletextpad=0.35,
        columnspacing=0.7,
        borderpad=0.2,
        labelspacing=0.10,
    )
    legend.get_frame().set_linewidth(0.5)
    legend.set_zorder(20)

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    QA_DIR.mkdir(parents=True, exist_ok=True)
    stem = FIGURE_DIR / f"e5_time_series_{level}_{metric}"
    from audit_panel_alignment import require_matplotlib_panel_alignment

    require_matplotlib_panel_alignment(
        figure,
        json_out=QA_DIR / f"{stem.name}.alignment.json",
        overlay_svg=QA_DIR / f"{stem.name}.alignment.svg",
        tolerance_pt=1.5,
        gutter_tolerance_pt=1.5,
        require_panel_labels=False,
        axes=[axis],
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
    return stem


def main() -> None:
    grouped = _read_summary()
    radio_maps = FinalRadioMaps(PROTOCOL.map_directory)
    series = {
        method: {
            level: _load_series(grouped[method][level], radio_maps)
            for level in LEVELS
        }
        for method in METHODS
    }
    manifest = {
        "schema_version": 1,
        "x_axis": "flight time from trajectory start (s)",
        "downlink_metric": "current contiguous outage duration (s)",
        "uplink_metric": "recorded mean-channel Shannon rate (MB/s)",
        "bandwidth_mhz": PROTOCOL.bandwidth_mhz,
        "mco_rate_method": (
            "Derived from the final A2G mean-SNR map at each recorded MCO "
            "position using the same 2 MHz Shannon-rate conversion as World."
        ),
        "figures": [],
    }
    arrays = {}
    for level in LEVELS:
        for metric in ("outage", "rate"):
            stem = _plot_metric(grouped, series, level, metric)
            manifest["figures"].append(
                {
                    "level": level,
                    "metric": metric,
                    "stem": str(stem.resolve()),
                }
            )
        for method in METHODS:
            key = f"{level}_{method}"
            arrays[f"{key}_time_s"] = series[method][level]["time_s"]
            arrays[f"{key}_outage_s"] = series[method][level]["outage_s"]
            arrays[f"{key}_rate_mb_s"] = series[method][level]["rate_mb_s"]
    np.savez_compressed(DATA_DIR / "time_series_source.npz", **arrays)
    (DATA_DIR / "time_series_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
