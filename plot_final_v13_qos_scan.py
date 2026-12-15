#!/usr/bin/env python3
"""Plot the final DRM-HO QoS-budget sweep.

The Q=5 observations come from the final eval-best result bundle.  The other
budgets come from the dedicated 1000-episode scan.  Keeping those sources
explicit avoids silently mixing archived scan data with the paper's final
reference operating point.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
import numpy as np


ROOT = Path(__file__).resolve().parent
FINAL_ROOT = ROOT / "journal_results" / "e5-final-v13-all-results-v1"
SCAN_ROOT = (
    ROOT / "journal_results" / "e5-v26-drm-qos-scan-v13-1000ep-v1"
)
FIGURE_ROOT = FINAL_ROOT / "figures" / "final_plot_v1" / "qos_scan"
SOURCE_ROOT = FINAL_ROOT / "source_data" / "final_plot_v1"
QA_ROOT = FINAL_ROOT / "qa" / "final_plot_v1" / "qos_scan"
SKILL_SCRIPTS = Path.home() / ".codex" / "skills" / "nature-figure" / "scripts"

QOS_VALUES = (2.0, 4.0, 5.0, 6.0, 8.0, 10.0)
SCAN_VALUES = (2.0, 4.0, 6.0, 8.0, 10.0)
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
        "axes.spines.right": True,
        "axes.spines.top": True,
        "axes.linewidth": 0.65,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.major.width": 0.55,
        "ytick.major.width": 0.55,
    }
)


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _load_scan_rows() -> dict[tuple[float, str], dict]:
    path = SCAN_ROOT / "scan_summary.csv"
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    selected = {}
    for row in rows:
        qos = float(row["qos_budget_s"])
        level = row["level"]
        if qos not in SCAN_VALUES or level not in LEVELS:
            continue
        selected[(qos, level)] = {
            "qos_s": qos,
            "level": level,
            "task_time_s": float(row["eval_best_task_time_s"]),
            "transmission_delay_s": float(
                row["eval_best_transmission_delay_s"]
            ),
            "cmax_s": float(row["eval_best_max_contiguous_outage_s"]),
            "mission_complete": row["eval_best_mission_complete"] == "True",
            "qos_feasible": row["eval_best_qos_feasible"] == "True",
            "source_episode": int(row["eval_best_episode"]),
            "source_kind": "1000ep_qos_scan",
            "source": str(path.resolve()),
        }
    missing = [
        (qos, level)
        for qos in SCAN_VALUES
        for level in LEVELS
        if (qos, level) not in selected
    ]
    if missing:
        raise ValueError(f"missing QoS scan rows: {missing}")
    return selected


def _load_q5_rows() -> dict[tuple[float, str], dict]:
    summary_path = FINAL_ROOT / "summary.json"
    payload = _read_json(summary_path)
    selected = {}
    for record in payload["records"]:
        if record["method_id"] != "drm_ho":
            continue
        level = record["level"]
        selected[(5.0, level)] = {
            "qos_s": 5.0,
            "level": level,
            "task_time_s": float(record["task_time_s"]),
            "transmission_delay_s": float(record["transmission_delay_s"]),
            "cmax_s": float(record["cmax_s"]),
            "mission_complete": bool(record["mission_complete"]),
            "qos_feasible": bool(record["qos_feasible"]),
            "source_episode": int(record["eval_best_episode"]),
            "source_kind": "final_eval_best",
            "source": str(summary_path.resolve()),
        }
    missing = [level for level in LEVELS if (5.0, level) not in selected]
    if missing:
        raise ValueError(f"missing final Q=5 rows: {missing}")
    return selected


def _ordered_rows() -> list[dict]:
    rows_by_key = _load_scan_rows()
    rows_by_key.update(_load_q5_rows())
    return [
        rows_by_key[(qos, level)]
        for level in LEVELS
        for qos in QOS_VALUES
    ]


def _plot(rows: list[dict], metric: str) -> Path:
    if metric == "task_time":
        field = "task_time_s"
        ylabel = r"Task completion time $T$ (s)"
        title = r"DRM-HO QoS sweep: $T$"
    elif metric == "transmission_delay":
        field = "transmission_delay_s"
        ylabel = r"Transmission delay $\tau$ (s)"
        title = r"DRM-HO QoS sweep: $\tau$"
    else:
        raise ValueError(metric)

    figure, axis = plt.subplots(1, 1, figsize=(89 / 25.4, 3.05))
    figure.subplots_adjust(left=0.155, right=0.965, bottom=0.17, top=0.80)
    axis.set_xlim(1.5, 10.5)
    axis.set_xticks(QOS_VALUES)
    axis.set_xlabel(r"Contiguous-outage budget $Q$ (s)", labelpad=2.0)
    axis.set_ylabel(ylabel, labelpad=3.0)
    axis.set_title(title, pad=5.0, fontweight="normal")
    axis.grid(False)
    for side in ("left", "right", "bottom", "top"):
        axis.spines[side].set_visible(True)
        axis.spines[side].set_linewidth(0.65)

    all_values = np.asarray([row[field] for row in rows], dtype=float)
    lower = max(0.0, np.floor(all_values.min() / 50.0) * 50.0 - 20.0)
    upper = np.ceil(all_values.max() / 50.0) * 50.0 + 20.0
    if upper - lower < 150.0:
        upper = lower + 150.0
    axis.set_ylim(lower, upper)
    axis.set_yticks(np.linspace(lower, upper, 6))
    axis.axvline(
        5.0,
        color="#777777",
        linewidth=0.65,
        linestyle=(0, (3.0, 2.5)),
        zorder=1.5,
    )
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
            markersize=4.2,
            markerfacecolor="white",
            markeredgewidth=0.85,
            linewidth=1.05,
            solid_capstyle="round",
            solid_joinstyle="round",
            zorder=3,
            rasterized=False,
        )
        handles.append(
            Line2D(
                [],
                [],
                color=LEVEL_COLORS[level],
                marker=LEVEL_MARKERS[level],
                markerfacecolor="white",
                markeredgewidth=0.85,
                markersize=4.2,
                linewidth=1.05,
                label=LEVEL_LABELS[level],
            )
        )

    legend = figure.legend(
        handles=handles,
        loc="upper right",
        bbox_to_anchor=(0.965, 0.950),
        bbox_transform=figure.transFigure,
        borderaxespad=0.0,
        ncol=3,
        prop=FontProperties(family="Times New Roman", size=5.6),
        frameon=True,
        fancybox=False,
        framealpha=0.84,
        facecolor="white",
        edgecolor="#A6A6A6",
        handlelength=1.45,
        handletextpad=0.4,
        columnspacing=0.75,
        borderpad=0.25,
        labelspacing=0.15,
    )
    legend.get_frame().set_linewidth(0.5)
    legend.set_zorder(20)

    FIGURE_ROOT.mkdir(parents=True, exist_ok=True)
    QA_ROOT.mkdir(parents=True, exist_ok=True)
    stem = FIGURE_ROOT / f"e5_qos_scan_{metric}"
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


def main() -> None:
    rows = _ordered_rows()
    SOURCE_ROOT.mkdir(parents=True, exist_ok=True)
    csv_path = SOURCE_ROOT / "e5_qos_scan_plot_data.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    np.savez_compressed(
        SOURCE_ROOT / "e5_qos_scan_plot_data.npz",
        qos_s=np.asarray([row["qos_s"] for row in rows], dtype=float),
        level=np.asarray([row["level"] for row in rows]),
        task_time_s=np.asarray(
            [row["task_time_s"] for row in rows], dtype=float
        ),
        transmission_delay_s=np.asarray(
            [row["transmission_delay_s"] for row in rows], dtype=float
        ),
        cmax_s=np.asarray([row["cmax_s"] for row in rows], dtype=float),
        qos_feasible=np.asarray(
            [row["qos_feasible"] for row in rows], dtype=bool
        ),
    )

    figures = {
        metric: str(_plot(rows, metric).with_suffix(".pdf").resolve())
        for metric in ("task_time", "transmission_delay")
    }
    manifest = {
        "schema_version": 1,
        "method": "DRM-HO",
        "qos_values_s": list(QOS_VALUES),
        "reference_qos_s": 5.0,
        "source_policy": {
            "q2_q4_q6_q8_q10": (
                "Dedicated 1000-episode DRM-HO scan, eval-best checkpoints."
            ),
            "q5": (
                "Final v13 DRM-HO eval-best result for the standard operating "
                "point."
            ),
        },
        "source_files": {
            "scan_summary": str((SCAN_ROOT / "scan_summary.csv").resolve()),
            "final_summary": str((FINAL_ROOT / "summary.json").resolve()),
        },
        "source_data_csv": str(csv_path.resolve()),
        "figures": figures,
        "records": rows,
    }
    (SOURCE_ROOT / "e5_qos_scan_plot_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
