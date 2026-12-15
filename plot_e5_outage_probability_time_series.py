#!/usr/bin/env python3
"""Plot G2A downlink outage probability for six E5 algorithms."""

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

from journal.final_radio_maps import FinalRadioMaps
from simulation_protocol import PROTOCOL


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "journal_results" / "e5-final-six-algorithm-results-v1"
SUMMARY = DATA_DIR / "summary.json"
FIGURE_DIR = DATA_DIR / "figures" / "outage_probability"
QA_DIR = DATA_DIR / "qa" / "outage_probability"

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
LOAD_TITLE = {
    "low": "Low load · 300 MB",
    "medium": "Medium load · 700 MB",
    "high": "High load · 1000 MB",
}

mpl.rcParams.update(
    {
        "font.family": ["Times New Roman", "Times", "DejaVu Serif"],
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.size": 7.0,
        "axes.labelsize": 6.8,
        "axes.titlesize": 7.8,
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


def _records() -> dict[str, dict[str, dict]]:
    payload = json.loads(SUMMARY.read_text(encoding="utf-8"))
    grouped = {method: {} for method in METHODS}
    for record in payload["records"]:
        grouped[record["method_id"]][record["level"]] = record
    return grouped


def _series(record: dict, maps: FinalRadioMaps) -> dict[str, np.ndarray]:
    with np.load(record["trajectory_path"], allow_pickle=False) as payload:
        times = np.asarray(payload["time_s"], dtype=float)
        if record["method_id"] == "mco_astar_eeap_pso":
            positions = np.asarray(payload["positions_world"], dtype=float) * 100.0
            probability = np.asarray(
                [maps.g2a_probability(point) for point in positions],
                dtype=float,
            )
        else:
            positions = np.asarray(payload["positions"], dtype=float) * 100.0
            probability = np.asarray(
                payload["g2a_outage_probability"],
                dtype=float,
            )
    if len(times) != len(probability):
        raise ValueError(f"inconsistent series length in {record['trajectory_path']}")
    if np.any(np.diff(times) < -1e-12):
        raise ValueError(f"non-monotone time series in {record['trajectory_path']}")
    if not np.all(np.isfinite(probability)):
        raise ValueError(f"non-finite outage probability in {record['trajectory_path']}")
    return {"time_s": times, "outage_probability": probability}


def _legend_label(record: dict) -> str:
    label = METHOD_SHORT[record["method_id"]]
    if not record["mission_complete"]:
        label += " (unfeasible)"
    return label


def _draw_grid(axis) -> None:
    segments = [
        [(value, 0.0), (value, 1000.0)]
        for value in (0.0, 250.0, 500.0, 750.0, 1000.0)
    ]
    segments.extend(
        [(0.0, value), (1000.0, value)]
        for value in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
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


def _plot(
    level: str,
    records: dict[str, dict[str, dict]],
    values: dict[str, dict[str, dict[str, np.ndarray]]],
) -> Path:
    figure, axis = plt.subplots(1, 1, figsize=(89 / 25.4, 3.05))
    figure.subplots_adjust(left=0.17, right=0.95, bottom=0.17, top=0.88)
    axis.set_xlim(0.0, 1000.0)
    axis.set_ylim(0.0, 1.0)
    axis.set_xticks([0.0, 250.0, 500.0, 750.0, 1000.0])
    axis.set_yticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    axis.set_xlabel("Flight time (s)", labelpad=2.0)
    axis.set_ylabel("Downlink outage probability", labelpad=3.0)
    axis.set_title(
        f"{LOAD_TITLE[level]} · Downlink outage probability",
        pad=4.0,
        fontweight="normal",
    )
    _draw_grid(axis)

    handles = []
    for method in METHODS:
        record = records[method][level]
        data = values[method][level]
        color = METHOD_COLORS[method]
        axis.plot(
            data["time_s"],
            data["outage_probability"],
            color=color,
            linewidth=0.85,
            linestyle="--" if method == "mco_astar_eeap_pso" else "-",
            rasterized=True,
            zorder=3.5,
        )
        handles.append(
            Line2D(
                [],
                [],
                color=color,
                linewidth=1.0,
                linestyle="--" if method == "mco_astar_eeap_pso" else "-",
                label=_legend_label(record),
            )
        )
        if not record["mission_complete"]:
            axis.plot(
                data["time_s"][-1],
                data["outage_probability"][-1],
                marker="x",
                markersize=5.0,
                markeredgewidth=1.1,
                color="#000000",
                linestyle="none",
                rasterized=True,
                zorder=8,
            )

    legend = axis.legend(
        handles=handles,
        loc="upper right",
        bbox_to_anchor=(0.99, 0.985),
        borderaxespad=0.0,
        ncol=2,
        prop=FontProperties(
            family="Times New Roman",
            size=5.0,
        ),
        frameon=True,
        fancybox=False,
        framealpha=0.78,
        facecolor="white",
        edgecolor="#A6A6A6",
        handlelength=1.4,
        handletextpad=0.35,
        columnspacing=0.7,
        borderpad=0.2,
        labelspacing=0.1,
    )
    legend.get_frame().set_linewidth(0.5)
    legend.set_zorder(20)

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    QA_DIR.mkdir(parents=True, exist_ok=True)
    stem = FIGURE_DIR / f"e5_outage_probability_{level}"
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
    records = _records()
    maps = FinalRadioMaps(PROTOCOL.map_directory)
    values = {
        method: {
            level: _series(records[method][level], maps)
            for level in LEVELS
        }
        for method in METHODS
    }
    arrays = {}
    figures = []
    for level in LEVELS:
        stem = _plot(level, records, values)
        figures.append({"level": level, "stem": str(stem.resolve())})
        for method in METHODS:
            key = f"{level}_{method}"
            arrays[f"{key}_time_s"] = values[method][level]["time_s"]
            arrays[f"{key}_outage_probability"] = values[method][level][
                "outage_probability"
            ]
    np.savez_compressed(DATA_DIR / "outage_probability_source.npz", **arrays)
    manifest = {
        "schema_version": 1,
        "metric": "G2A downlink outage probability",
        "threshold": PROTOCOL.outage_probability_threshold,
        "mco_source": "FinalRadioMaps.g2a_probability at replay positions",
        "figures": figures,
    }
    (DATA_DIR / "outage_probability_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
