#!/usr/bin/env python3
"""Plot mean uplink rate for six E5 algorithms at each payload level."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "journal_results" / "e5-final-six-algorithm-results-v1"
SOURCE = DATA_DIR / "time_series_source.npz"
SUMMARY = DATA_DIR / "summary.json"
FIGURE_DIR = DATA_DIR / "figures" / "uplink_rate_mean"
QA_DIR = DATA_DIR / "qa" / "uplink_rate_mean"

LEVELS = ("low", "medium", "high")
LEVEL_TITLE = {
    "low": "Low load · 300 MB",
    "medium": "Medium load · 700 MB",
    "high": "High load · 1000 MB",
}
METHODS = (
    "drm_ho",
    "distance_tsp_ca_td3",
    "mco_astar_eeap_pso",
    "eega_td3",
    "capud_g2a_tsp_ppo",
    "sa_d3qn",
)
METHOD_LABELS = {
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
METHOD_HATCHES = {
    "drm_ho": "///",
    "distance_tsp_ca_td3": "\\\\\\\\",
    "mco_astar_eeap_pso": "xx",
    "eega_td3": "..",
    "capud_g2a_tsp_ppo": "++",
    "sa_d3qn": "**",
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
        "xtick.labelsize": 5.8,
        "ytick.labelsize": 6.0,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": 0.65,
        "xtick.direction": "out",
        "ytick.direction": "in",
        "xtick.major.width": 0.55,
        "ytick.major.width": 0.55,
        "hatch.linewidth": 0.55,
    }
)


def _summary() -> dict[tuple[str, str], dict]:
    payload = json.loads(SUMMARY.read_text(encoding="utf-8"))
    return {
        (record["method_id"], record["level"]): record
        for record in payload["records"]
    }


def _mean_rates(records: dict[tuple[str, str], dict]) -> list[dict]:
    rows = []
    with np.load(SOURCE, allow_pickle=False) as payload:
        for level in LEVELS:
            for method in METHODS:
                key = f"{level}_{method}"
                times = np.asarray(payload[f"{key}_time_s"], dtype=float)
                rates = np.asarray(payload[f"{key}_rate_mb_s"], dtype=float)
                if len(times) != len(rates) or len(times) < 2:
                    raise ValueError(f"invalid time series for {level}/{method}")
                if np.any(np.diff(times) <= 0.0):
                    raise ValueError(f"flight time is not strictly increasing for {level}/{method}")
                average_rate = float(np.mean(rates))
                record = records[(method, level)]
                rows.append(
                    {
                        "method_id": method,
                        "method": METHOD_LABELS[method],
                        "level": level,
                        "mean_uplink_rate_mb_s": average_rate,
                        "trajectory_duration_s": float(times[-1] - times[0]),
                        "mission_complete": bool(record["mission_complete"]),
                        "qos_feasible": bool(record["qos_feasible"]),
                    }
                )
    return rows


def _plot(level: str, rows: list[dict]) -> Path:
    selected = [row for row in rows if row["level"] == level]
    figure, axis = plt.subplots(1, 1, figsize=(89 / 25.4, 2.75))
    figure.subplots_adjust(left=0.17, right=0.985, bottom=0.24, top=0.87)
    positions = np.arange(len(selected), dtype=float)
    bars = axis.bar(
        positions,
        [row["mean_uplink_rate_mb_s"] for row in selected],
        width=0.68,
        color=[METHOD_COLORS[row["method_id"]] for row in selected],
        edgecolor="#202020",
        linewidth=0.65,
        hatch=[METHOD_HATCHES[row["method_id"]] for row in selected],
        alpha=0.90,
        zorder=3,
    )
    labels = [
        (
            f"{METHOD_LABELS[row['method_id']]}\n(unfeasible)"
            if not row["mission_complete"]
            else METHOD_LABELS[row["method_id"]]
        )
        for row in selected
    ]
    axis.set_xticks(positions, labels)
    axis.set_ylabel("Mean uplink rate (MB/s)")
    axis.set_title(
        f"{LEVEL_TITLE[level]} · Mean uplink rate",
        pad=5.0,
        fontweight="normal",
    )
    axis.set_xlim(-0.55, len(selected) - 0.45)
    axis.set_ylim(0.0, 3.0)
    axis.set_yticks([0.0, 0.5, 1.0, 1.5, 2.0, 2.5])
    axis.tick_params(axis="y", pad=4.0)
    axis.tick_params(axis="x", pad=3.0)
    axis.grid(axis="y", color="#D8D8D8", linewidth=0.35, alpha=0.65)
    axis.set_axisbelow(True)
    for bar, row in zip(bars, selected):
        axis.annotate(
            f"{row['mean_uplink_rate_mb_s']:.2f}",
            xy=(bar.get_x() + bar.get_width() / 2.0, bar.get_height()),
            xytext=(0.0, 2.0),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=5.4,
            color="#202020",
        )

    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    QA_DIR.mkdir(parents=True, exist_ok=True)
    stem = FIGURE_DIR / f"e5_mean_uplink_rate_{level}"
    from audit_panel_alignment import require_matplotlib_panel_alignment

    figure.canvas.draw()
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
    records = _summary()
    rows = _mean_rates(records)
    manifest = {
        "schema_version": 1,
        "averaging_method": (
            "Arithmetic mean over every uplink-rate sample on the complete "
            "trajectory; all samples have the same 0.1 s time-slot weight."
        ),
        "records": rows,
        "figures": [],
    }
    for level in LEVELS:
        stem = _plot(level, rows)
        manifest["figures"].append(
            {
                "level": level,
                "stem": str(stem.resolve()),
            }
        )
    (DATA_DIR / "mean_uplink_rate.csv").write_text(
        "\n".join(
            [
                "method,level,mean_uplink_rate_mb_s,trajectory_duration_s,"
                "mission_complete,qos_feasible",
                *[
                    f"{row['method']},{row['level']},"
                    f"{row['mean_uplink_rate_mb_s']:.9f},"
                    f"{row['trajectory_duration_s']:.3f},"
                    f"{row['mission_complete']},{row['qos_feasible']}"
                    for row in rows
                ],
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (DATA_DIR / "mean_uplink_rate_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
