#!/usr/bin/env python3
"""Render the eight B20 end-to-end algorithms as independent trajectory figures."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MultipleLocator
import numpy as np

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "journal_results" / "b20-eight-algorithms"
FIGURE_DIR = DATA_DIR / "figures"
QA_DIR = DATA_DIR / "qa"
SKILL_SCRIPTS = Path.home() / ".codex/skills/nature-figure/scripts"
if str(SKILL_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SKILL_SCRIPTS))

from audit_panel_alignment import require_matplotlib_panel_alignment


LEVEL_ORDER = ("low", "medium", "high")
LEVEL_LABELS = {
    "low": "Low",
    "medium": "Medium",
    "high": "High",
}
LEVEL_COLORS = {
    "low": "#202020",
    "medium": "#C2185B",
    "high": "#1565C0",
}
METHOD_ORDER = (
    "DRM-HO",
    "Communication-TSP + CA-TD3",
    "Distance-TSP + CA-TD3",
    "MCO-A* + EEAP-PSO",
    "EEGA + TD3",
    "CAPUD-inspired PPO",
    "SA-D3QN",
    "Wu A* + PSO",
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
    value = method.lower().replace("*", "-astar").replace("+", "-plus")
    return "".join(
        char for char in value if char.isalnum() or char in "-_"
    ).strip("-")


def _load_metrics() -> dict:
    return json.loads((DATA_DIR / "metrics.json").read_text(encoding="utf-8"))


def _records(payload: dict) -> dict[str, dict[str, dict]]:
    grouped: dict[str, dict[str, dict]] = {method: {} for method in METHOD_ORDER}
    for record in payload["records"]:
        method = record["method"]
        level = record["level"]
        if method not in grouped or level not in LEVEL_ORDER:
            raise ValueError(f"unexpected B20 record: {method} / {level}")
        grouped[method][level] = record
    for method in METHOD_ORDER:
        missing = set(LEVEL_ORDER) - grouped[method].keys()
        if missing:
            raise ValueError(f"{method} is missing levels: {sorted(missing)}")
    return grouped


def _line_label(record: dict) -> str:
    label = LEVEL_LABELS[record["level"]]
    if not record["mission_complete"] or not record["qos_feasible"]:
        label += " (unfeasible)"
    return label


def _draw_figure(
    method: str,
    records: dict[str, dict],
    protocol: dict,
) -> plt.Figure:
    fig = plt.figure(figsize=(3.50, 4.10))
    axis = fig.add_axes([0.19, 0.08, 0.78, 0.666])

    low = np.asarray(protocol["inspection_xy_m"], dtype=float)
    start = np.asarray(protocol["start_xy_m"], dtype=float)
    end = np.asarray(protocol["end_xy_m"], dtype=float)

    axis.scatter(
        low[:, 0],
        low[:, 1],
        marker="^",
        s=33,
        facecolor="#F5F5F5",
        edgecolor="#303030",
        linewidth=0.65,
        zorder=6,
    )
    axis.scatter(
        start[0],
        start[1],
        marker="o",
        s=36,
        facecolor="#D32F2F",
        edgecolor="white",
        linewidth=0.65,
        zorder=8,
    )
    axis.scatter(
        end[0],
        end[1],
        marker="s",
        s=31,
        facecolor="#F57C00",
        edgecolor="white",
        linewidth=0.65,
        zorder=8,
    )

    for level_index, level in enumerate(LEVEL_ORDER):
        record = records[level]
        with np.load(record["trajectory_source"]) as payload:
            positions = np.asarray(payload["positions_m"], dtype=float)
        axis.plot(
            positions[:, 0],
            positions[:, 1],
            color=LEVEL_COLORS[level],
            linestyle="-",
            linewidth=1.25,
            solid_capstyle="round",
            solid_joinstyle="round",
            zorder=4 + level_index,
        )

    axis.set_xlim(0.0, float(protocol["area_m"]))
    axis.set_ylim(0.0, float(protocol["area_m"]))
    axis.set_aspect("equal", adjustable="box")
    axis.xaxis.set_major_locator(MultipleLocator(500.0))
    axis.yaxis.set_major_locator(MultipleLocator(500.0))
    axis.set_xlabel("X (m)", labelpad=2.0)
    axis.set_ylabel("Y (m)", labelpad=2.0)
    axis.grid(color="#D8D8D8", linewidth=0.35, alpha=0.7)
    axis.set_axisbelow(True)
    axis.set_title(method, pad=5.0, fontweight="normal")

    path_handles = [
        Line2D(
            [],
            [],
            color=LEVEL_COLORS[level],
            linewidth=1.25,
            linestyle="-",
            label=_line_label(records[level]),
        )
        for level in LEVEL_ORDER
    ]
    point_handles = [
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
            marker="s",
            linestyle="none",
            markersize=3.8,
            markerfacecolor="#F57C00",
            markeredgecolor="white",
            markeredgewidth=0.5,
            label="End",
        ),
        Line2D(
            [],
            [],
            marker="^",
            linestyle="none",
            markersize=4.1,
            markerfacecolor="#F5F5F5",
            markeredgecolor="#303030",
            markeredgewidth=0.55,
            label="Inspection point",
        ),
    ]
    legend = fig.legend(
        handles=path_handles + point_handles,
        loc="upper left",
        bbox_to_anchor=(0.02, 0.985),
        borderaxespad=0.0,
        borderpad=0.32,
        handlelength=1.7,
        handletextpad=0.5,
        labelspacing=0.18,
        fontsize=5.4,
        frameon=True,
        fancybox=False,
        facecolor="white",
        edgecolor="#888888",
        framealpha=0.78,
    )
    legend.get_frame().set_linewidth(0.5)
    legend.set_zorder(20)

    fig.canvas.draw()
    return fig


def _save_formats(fig: plt.Figure, stem: Path) -> None:
    fig.savefig(stem.with_suffix(".pdf"))
    fig.savefig(stem.with_suffix(".svg"))
    fig.savefig(stem.with_suffix(".png"), dpi=600)
    fig.savefig(
        stem.with_suffix(".tiff"),
        dpi=600,
        pil_kwargs={"compression": "tiff_lzw"},
    )


def main() -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    QA_DIR.mkdir(parents=True, exist_ok=True)
    payload = _load_metrics()
    protocol = payload["protocol"]
    grouped = _records(payload)
    manifest = []
    for method in METHOD_ORDER:
        fig = _draw_figure(method, grouped[method], protocol)
        stem = FIGURE_DIR / f"b20_trajectory_{_slug(method)}"
        require_matplotlib_panel_alignment(
            fig,
            json_out=QA_DIR / f"{stem.name}.alignment-layout.json",
            tolerance_pt=1.5,
            gutter_tolerance_pt=1.5,
            require_panel_labels=False,
            strict=True,
        )
        _save_formats(fig, stem)
        plt.close(fig)
        manifest.append(
            {
                "method": method,
                "pdf": str(stem.with_suffix(".pdf").resolve()),
                "svg": str(stem.with_suffix(".svg").resolve()),
                "png": str(stem.with_suffix(".png").resolve()),
                "tiff": str(stem.with_suffix(".tiff").resolve()),
                "trajectory_sources": {
                    level: grouped[method][level]["trajectory_source"]
                    for level in LEVEL_ORDER
                },
                "feasibility": {
                    level: {
                        "mission_complete": grouped[method][level]["mission_complete"],
                        "qos_feasible": grouped[method][level]["qos_feasible"],
                    }
                    for level in LEVEL_ORDER
                },
            }
        )
    (DATA_DIR / "figure_manifest.json").write_text(
        json.dumps(
            {
                "schema": "b20-eight-algorithm-trajectory-figures-v1",
                "protocol_version": protocol["version"],
                "bandwidth_mhz": protocol["bandwidth_mhz"],
                "map_background": False,
                "figures": manifest,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(DATA_DIR / "figure_manifest.json")


if __name__ == "__main__":
    main()
