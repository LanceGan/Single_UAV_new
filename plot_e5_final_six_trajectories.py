#!/usr/bin/env python3
"""Plot the final E5 trajectory comparison for six algorithms."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
import numpy as np

from simulation_protocol import PROTOCOL


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "journal_results" / "e5-final-six-algorithm-results-v1"
FIGURE_DIR = DATA_DIR / "figures"
QA_DIR = DATA_DIR / "qa"
SUMMARY = DATA_DIR / "summary.json"

LEVELS = ("low", "medium", "high")
LEVEL_LABELS = {"low": "Low", "medium": "Medium", "high": "High"}
LEVEL_COLORS = {
    "low": "#202020",
    "medium": "#C2185B",
    "high": "#1565C0",
}
METHOD_IDS = (
    "drm_ho",
    "distance_tsp_ca_td3",
    "mco_astar_eeap_pso",
    "eega_td3",
    "capud_g2a_tsp_ppo",
    "sa_d3qn",
)
METHOD_DISPLAY = {
    "drm_ho": "DRM-HO",
    "distance_tsp_ca_td3": "Distance-TSP + CA-TD3",
    "mco_astar_eeap_pso": "MCO-A* + EEAP-PSO",
    "eega_td3": "EEGA + TD3",
    "capud_g2a_tsp_ppo": "CAPUD-inspired PPO",
    "sa_d3qn": "SA-D3QN",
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


def _slug(method: str) -> str:
    return (
        method.replace("*", "-astar")
        .replace("+", "-plus")
        .replace(" ", "-")
        .lower()
    )


def _load_summary() -> tuple[dict, dict[str, dict[str, dict]]]:
    payload = json.loads(SUMMARY.read_text(encoding="utf-8"))
    grouped: dict[str, dict[str, dict]] = {
        method: {} for method in METHOD_IDS
    }
    for record in payload["records"]:
        grouped[record["method_id"]][record["level"]] = record
    missing_trajectories = [
        f"{method}/{level}"
        for method in METHOD_IDS
        for level in LEVELS
        if not grouped[method][level]["trajectory_available"]
    ]
    if missing_trajectories:
        joined = ", ".join(missing_trajectories)
        raise FileNotFoundError(
            "Exact eval-best replay trajectories are unavailable for: "
            f"{joined}. Push the corresponding eval-best actor checkpoints; "
            "preflight or historical proxy paths are not accepted as results."
        )
    return payload, grouped


def _positions(path: str) -> np.ndarray:
    with np.load(path, allow_pickle=False) as payload:
        if "positions_world" in payload.files:
            positions = np.asarray(payload["positions_world"], dtype=float)
            return positions * 100.0
        positions = np.asarray(payload["positions"], dtype=float)
    if positions.size == 0:
        raise ValueError(f"empty trajectory: {path}")
    if float(np.max(np.abs(positions))) <= 30.0:
        positions = positions * 100.0
    return positions


def _line_label(record: dict) -> str:
    label = rf"$I^{{\mathrm{{{record['level']}}}}}$"
    if not record["mission_complete"]:
        label += " (unfeasible)"
    return label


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
        rasterized=True,
    )
    axis.scatter(
        [start[0]],
        [start[1]],
        marker="o",
        s=34,
        facecolor="#D32F2F",
        edgecolor="white",
        linewidth=0.6,
        zorder=10,
        rasterized=True,
    )
    axis.scatter(
        [end[0]],
        [end[1]],
        marker="s",
        s=30,
        facecolor="#F57C00",
        edgecolor="white",
        linewidth=0.6,
        zorder=10,
        rasterized=True,
    )


def _style_axis(
    axis,
    title: str | None = None,
) -> None:
    axis.set_xlim(0.0, float(PROTOCOL.area_m))
    axis.set_ylim(0.0, float(PROTOCOL.area_m))
    axis.set_aspect("equal", adjustable="box")
    axis.set_xticks([0.0, 500.0, 1000.0, 1500.0, 2000.0])
    axis.set_yticks([0.0, 500.0, 1000.0, 1500.0, 2000.0])
    axis.set_xlabel("X (m)", labelpad=2.0)
    axis.set_ylabel("Y (m)", labelpad=2.0)
    segments = []
    for value in (0.0, 500.0, 1000.0, 1500.0, 2000.0):
        segments.append([(value, 0.0), (value, float(PROTOCOL.area_m))])
        segments.append([(0.0, value), (float(PROTOCOL.area_m), value)])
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
    axis.set_axisbelow(True)
    if title:
        axis.set_title(title, pad=5.0, fontweight="normal")


def _draw_method(
    axis,
    _method: str,
    records: dict[str, dict],
) -> None:
    _draw_landmarks(axis)
    for level_index, level in enumerate(LEVELS):
        record = records[level]
        positions = _positions(record["trajectory_path"])
        axis.plot(
            positions[:, 0],
            positions[:, 1],
            color=LEVEL_COLORS[level],
            linestyle="-",
            linewidth=1.25,
            solid_capstyle="round",
            solid_joinstyle="round",
            zorder=4 + level_index,
            rasterized=True,
        )
        if not record["mission_complete"]:
            axis.plot(
                positions[-1, 0],
                positions[-1, 1],
                marker="x",
                markersize=6.0,
                markeredgewidth=1.25,
                color="#000000",
                linestyle="none",
                zorder=10,
                rasterized=True,
            )
def _legend_handles(records: dict[str, dict]) -> list[Line2D]:
    points = [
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
            # The internal legend derives its text colour from this handle.
            markerfacecolor="#303030",
            markeredgecolor="#303030",
            markeredgewidth=0.55,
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
    paths = [
        Line2D(
            [],
            [],
            color=LEVEL_COLORS[level],
            linewidth=1.25,
            linestyle="-",
            label=_line_label(records[level]),
        )
        for level in LEVELS
    ]
    return points + paths


def _compact_internal_legend(axis, handles: list[Line2D]):
    marker_symbols = {"o": "●", "s": "■", "^": "▲", "x": "x"}
    proxies = []
    colors = []
    for handle in handles:
        marker = handle.get_marker()
        if marker in marker_symbols:
            symbol = marker_symbols[marker]
            color = handle.get_markerfacecolor()
            if str(color).lower() in {"none", "transparent"}:
                color = handle.get_color()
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
        bbox_to_anchor=(0.988, 0.988),
        bbox_transform=axis.transAxes,
        borderaxespad=0.0,
        ncol=2,
        prop=FontProperties(
            family="Times New Roman",
            size=7.2,
        ),
        frameon=True,
        fancybox=False,
        framealpha=0.75,
        facecolor="white",
        edgecolor="#A6A6A6",
        handlelength=0.0,
        handletextpad=0.0,
        columnspacing=0.55,
        borderpad=0.15,
        labelspacing=0.10,
    )
    legend.get_frame().set_linewidth(0.5)
    legend.set_zorder(20)
    for text, color in zip(legend.get_texts(), colors):
        text.set_color(color)
    return legend


def _save_formats(figure, stem: Path) -> None:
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


def _draw_individual(
    method: str,
    records: dict[str, dict],
) -> tuple[plt.Figure, plt.Axes]:
    figure, axis = plt.subplots(1, 1, figsize=(89 / 25.4, 3.90))
    figure.subplots_adjust(left=0.16, right=0.96, bottom=0.15, top=0.90)
    _style_axis(axis, METHOD_DISPLAY[method])
    _draw_method(axis, method, records)
    _compact_internal_legend(axis, _legend_handles(records))
    return figure, axis


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=METHOD_IDS,
        default=METHOD_IDS,
        help="Regenerate only the selected method figures.",
    )
    args = parser.parse_args()
    payload, grouped = _load_summary()
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    QA_DIR.mkdir(parents=True, exist_ok=True)
    from audit_panel_alignment import require_matplotlib_panel_alignment

    manifest_path = DATA_DIR / "figure_manifest.json"
    existing_manifest = (
        json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest_path.is_file()
        else {}
    )
    figure_manifest = {
        entry["method"]: entry
        for entry in existing_manifest.get("individual_figures", [])
    }
    for method in args.methods:
        figure, axis = _draw_individual(method, grouped[method])
        stem = FIGURE_DIR / f"e5_trajectory_{_slug(method)}"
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
        _save_formats(figure, stem)
        figure_manifest[METHOD_DISPLAY[method]] = {
            "method": METHOD_DISPLAY[method],
            "stem": str(stem.resolve()),
            "trajectory_sources": {
                level: grouped[method][level]["trajectory_path"]
                for level in LEVELS
            },
        }

    manifest_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "source_summary": str(SUMMARY.resolve()),
                "individual_figures": [
                    figure_manifest[display]
                    for display in (
                        METHOD_DISPLAY[method] for method in METHOD_IDS
                    )
                    if display in figure_manifest
                ],
                "selection_rule": payload["selection_rule"],
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(manifest_path)


if __name__ == "__main__":
    main()
