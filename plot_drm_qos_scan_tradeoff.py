#!/usr/bin/env python3
"""Plot DRM-HO QoS sweep results for task time and transmission delay."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
import numpy as np


ROOT = Path(__file__).resolve().parent
SHORT_ROOT = ROOT / "journal_results" / "e5-v22-drm-qos-scan-short-run-v1"
FINAL_ROOT = ROOT / "journal_results" / "e5-final-six-algorithm-results-v1"
OUTPUT = FINAL_ROOT / "figures" / "qos_scan"
QA_DIR = FINAL_ROOT / "qa" / "qos_scan"

QOS_VALUES = (2, 4, 5, 6, 8, 10)
LEVELS = ("low", "medium", "high")
LEVEL_LABELS = {"low": "Low", "medium": "Medium", "high": "High"}
LEVEL_COLORS = {
    "low": "#202020",
    "medium": "#C2185B",
    "high": "#1565C0",
}
LEVEL_MARKERS = {"low": "o", "medium": "s", "high": "^"}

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


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _best(path: Path) -> dict:
    payload = _read_json(path)
    return payload.get("eval_best") or payload.get("best") or {}


def _scan_rows() -> list[dict]:
    rows = []
    for qos in (2, 4, 6, 8, 10):
        for level in LEVELS:
            source = (
                SHORT_ROOT
                / f"qos{qos}"
                / "baseline"
                / level
                / "td3_bc"
                / "eval_history.json"
            )
            best = _best(source)
            rows.append(
                {
                    "qos_s": float(qos),
                    "level": level,
                    "task_time_s": float(best["task_time_s"]),
                    "transmission_delay_s": float(
                        best["transmission_delay_s"]
                    ),
                    "cmax_s": float(best["outage_time_s"]),
                    "source_episode": best.get("episode"),
                    "source_kind": "100ep_qos_scan",
                    "source": str(source.resolve()),
                }
            )
    for level in ("low", "medium"):
        source = (
            FINAL_ROOT
            / "source_metadata"
            / f"win1_drm_{level}"
            / "eval_history.json"
        )
        best = _best(source)
        rows.append(
            {
                "qos_s": 5.0,
                "level": level,
                "task_time_s": float(best["task_time_s"]),
                "transmission_delay_s": float(
                    best["transmission_delay_s"]
                ),
                "cmax_s": float(best["outage_time_s"]),
                "source_episode": best.get("episode"),
                "source_kind": "1000ep_baseline",
                "source": str(source.resolve()),
            }
        )
    high_source = (
        SHORT_ROOT
        / "qos8"
        / "baseline"
        / "high"
        / "td3_bc"
        / "eval_history.json"
    )
    high_best = _best(high_source)
    rows.append(
        {
            "qos_s": 5.0,
            "level": "high",
            "task_time_s": float(high_best["task_time_s"]),
            "transmission_delay_s": float(
                high_best["transmission_delay_s"]
            ),
            "cmax_s": float(high_best["outage_time_s"]),
            "source_episode": high_best.get("episode"),
            "source_kind": "archived_complete_q8_result",
            "source": str(high_source.resolve()),
        }
    )
    rows.sort(key=lambda row: (LEVELS.index(row["level"]), row["qos_s"]))
    return rows


def _draw_grid(axis) -> None:
    x_values = QOS_VALUES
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


def _plot(rows: list[dict], metric: str) -> Path:
    field = "task_time_s" if metric == "task_time" else "transmission_delay_s"
    ylabel = (
        "Task completion time T (s)"
        if metric == "task_time"
        else "Transmission delay τ (s)"
    )
    title = (
        "DRM-HO QoS scan · Task completion time"
        if metric == "task_time"
        else "DRM-HO QoS scan · Transmission delay"
    )
    figure, axis = plt.subplots(1, 1, figsize=(89 / 25.4, 2.85))
    figure.subplots_adjust(left=0.15, right=0.97, bottom=0.18, top=0.88)
    axis.set_xlim(1.5, 10.5)
    axis.set_xticks(QOS_VALUES)
    axis.set_xlabel("QoS budget Q (s)", labelpad=2.0)
    axis.set_ylabel(ylabel, labelpad=3.0)
    axis.set_title(title, pad=5.0, fontweight="normal")
    if metric == "task_time":
        axis.set_ylim(350.0, 800.0)
        axis.set_yticks([400.0, 500.0, 600.0, 700.0, 800.0])
    else:
        axis.set_ylim(80.0, 400.0)
        axis.set_yticks([100.0, 150.0, 200.0, 250.0, 300.0, 350.0, 400.0])
    axis.grid(False)
    _draw_grid(axis)

    handles = []
    for level in LEVELS:
        selected = [row for row in rows if row["level"] == level]
        qos = np.asarray([row["qos_s"] for row in selected], dtype=float)
        values = np.asarray([row[field] for row in selected], dtype=float)
        axis.plot(
            qos,
            values,
            color=LEVEL_COLORS[level],
            marker=LEVEL_MARKERS[level],
            markersize=4.3,
            markeredgewidth=0.65,
            linewidth=1.10,
            solid_capstyle="round",
            solid_joinstyle="round",
            rasterized=True,
            zorder=3,
        )
        handles.append(
            Line2D(
                [],
                [],
                color=LEVEL_COLORS[level],
                marker=LEVEL_MARKERS[level],
                markersize=4.3,
                markeredgewidth=0.65,
                linewidth=1.10,
                label=LEVEL_LABELS[level],
            )
        )

    legend = axis.legend(
        handles=handles,
        loc="upper right",
        bbox_to_anchor=(0.985, 0.985),
        borderaxespad=0.0,
        ncol=1,
        prop=FontProperties(
            family="Times New Roman",
            size=5.8,
        ),
        frameon=True,
        fancybox=False,
        framealpha=0.82,
        facecolor="white",
        edgecolor="#A6A6A6",
        handlelength=1.6,
        handletextpad=0.4,
        borderpad=0.25,
        labelspacing=0.15,
    )
    legend.get_frame().set_linewidth(0.5)
    legend.set_zorder(20)

    OUTPUT.mkdir(parents=True, exist_ok=True)
    QA_DIR.mkdir(parents=True, exist_ok=True)
    stem = OUTPUT / f"drm_qos_scan_{metric}"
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
    rows = _scan_rows()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    source_stem = FINAL_ROOT / "drm_qos_scan_plot_data"
    np.savez_compressed(
        source_stem.with_suffix(".npz"),
        qos_s=np.asarray([row["qos_s"] for row in rows], dtype=float),
        level=np.asarray([row["level"] for row in rows]),
        task_time_s=np.asarray(
            [row["task_time_s"] for row in rows],
            dtype=float,
        ),
        transmission_delay_s=np.asarray(
            [row["transmission_delay_s"] for row in rows],
            dtype=float,
        ),
    )
    with source_stem.with_suffix(".csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    figures = {
        metric: str(_plot(rows, metric).resolve())
        for metric in ("task_time", "transmission_delay")
    }
    (FINAL_ROOT / "drm_qos_scan_plot_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "qos_values_s": list(QOS_VALUES),
                "q5_sources": {
                    "low": "1000ep win1 result",
                    "medium": "1000ep win1 result",
                    "high": "archived complete 8/8, 1000 MB result from Q=8 short scan",
                },
                "figures": figures,
                "records": rows,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(json.dumps({"figures": figures, "rows": rows}, indent=2))


if __name__ == "__main__":
    main()
