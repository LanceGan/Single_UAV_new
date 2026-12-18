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
from matplotlib.transforms import Bbox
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
METRICS = ("task_time", "transmission_delay", "outage_peak")
LEVELS = ("low", "medium", "high")
LEVEL_LABELS = {"low": "Low", "medium": "Medium", "high": "High"}
LEVEL_COLORS = {
    "low": "#202020",
    "medium": "#C2185B",
    "high": "#1565C0",
}
LEVEL_MARKERS = {"low": "o", "medium": "s", "high": "^"}
QOS_LINE_COLOR = "#777777"
QOS_LINE_STYLE = (0, (3.0, 2.5))
INFEASIBLE_COLOR = "#111111"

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


def _metric_spec(metric: str) -> dict:
    if metric == "task_time":
        return {
            "field": "task_time_s",
            "ylabel": r"Task completion time $T$ (s)",
            "ylabel_size": 6.8,
            "offsets": {
                "low": (0.0, -8.0, "center", "top"),
                "medium": (-5.0, 6.0, "right", "bottom"),
                "high": (5.0, 6.0, "left", "bottom"),
            },
        }
    if metric == "transmission_delay":
        return {
            "field": "transmission_delay_s",
            "ylabel": r"Transmission delay $\tau$ (s)",
            "ylabel_size": 6.8,
            "offsets": {
                "low": (0.0, 6.0, "center", "bottom"),
                "medium": (-5.0, -8.0, "right", "top"),
                "high": (5.0, 6.0, "left", "bottom"),
            },
        }
    if metric == "outage_peak":
        return {
            "field": "cmax_s",
            "ylabel": "Peak contiguous G2A outage (s)",
            "ylabel_size": 6.8,
            "offsets": {
                "low": (0.0, -8.0, "center", "top"),
                "medium": (-5.0, 6.0, "right", "bottom"),
                "high": (5.0, 6.0, "left", "bottom"),
            },
        }
    raise ValueError(metric)


def _infeasible(row: dict) -> bool:
    return not bool(row["qos_feasible"])


def _value_label(value: float) -> str:
    return f"{float(value):.1f}"


def _y_limits(rows: list[dict], metric: str, field: str) -> tuple[float, float]:
    if metric == "outage_peak":
        return 0.0, 10.5
    all_values = np.asarray([row[field] for row in rows], dtype=float)
    lower = max(0.0, np.floor(all_values.min() / 50.0) * 50.0 - 20.0)
    upper = np.ceil(all_values.max() / 50.0) * 50.0 + 20.0
    if upper - lower < 150.0:
        upper = lower + 150.0
    return lower, upper


def _status_handle(
    *,
    marker: str | None = None,
    color: str = "none",
    linestyle: str | tuple = "none",
    linewidth: float = 0.0,
    label: str = "",
) -> Line2D:
    return Line2D(
        [],
        [],
        marker=marker,
        color=color,
        linestyle=linestyle,
        linewidth=linewidth,
        markersize=4.8 if marker else 0.0,
        markeredgewidth=1.0 if marker else 0.0,
        label=label,
    )


def _segment_intersects_bbox(
    point_a: np.ndarray,
    point_b: np.ndarray,
    bbox: Bbox,
) -> bool:
    """Return whether a display-space segment intersects a padded bbox."""
    x0, y0, x1, y1 = bbox.x0, bbox.y0, bbox.x1, bbox.y1
    dx = float(point_b[0] - point_a[0])
    dy = float(point_b[1] - point_a[1])
    p = (-dx, dx, -dy, dy)
    q = (
        float(point_a[0] - x0),
        float(x1 - point_a[0]),
        float(point_a[1] - y0),
        float(y1 - point_a[1]),
    )
    u0, u1 = 0.0, 1.0
    for pk, qk in zip(p, q):
        if abs(pk) <= 1e-12:
            if qk < 0.0:
                return False
            continue
        ratio = qk / pk
        if pk < 0.0:
            u0 = max(u0, ratio)
        else:
            u1 = min(u1, ratio)
        if u0 > u1:
            return False
    return True


def _candidate_offsets(preferred: tuple[float, float, str, str]):
    generic = [
        (0.0, 8.0, "center", "bottom"),
        (0.0, -9.0, "center", "top"),
        (7.0, 7.0, "left", "bottom"),
        (-7.0, 7.0, "right", "bottom"),
        (7.0, -8.0, "left", "top"),
        (-7.0, -8.0, "right", "top"),
        (12.0, 0.0, "left", "center"),
        (-12.0, 0.0, "right", "center"),
        (0.0, 14.0, "center", "bottom"),
        (0.0, -15.0, "center", "top"),
        (11.0, 11.0, "left", "bottom"),
        (-11.0, 11.0, "right", "bottom"),
        (11.0, -12.0, "left", "top"),
        (-11.0, -12.0, "right", "top"),
        (18.0, 5.0, "left", "bottom"),
        (-18.0, 5.0, "right", "bottom"),
        (18.0, -6.0, "left", "top"),
        (-18.0, -6.0, "right", "top"),
    ]
    seen = set()
    candidates = []
    for candidate in (preferred, *generic):
        if candidate not in seen:
            candidates.append(candidate)
            seen.add(candidate)
    return candidates


def _place_value_annotations(
    figure,
    axis,
    rows: list[dict],
    spec: dict,
) -> None:
    """Place labels without crossing curves, the budget line, or other labels."""
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    px_per_pt = float(figure.dpi) / 72.0
    text_pad = 1.1 * px_per_pt
    line_pad = 1.3 * px_per_pt
    raw_axes_bbox = axis.get_window_extent(renderer)
    axes_inset = 1.0 * px_per_pt
    axes_bbox = Bbox.from_extents(
        raw_axes_bbox.x0 + axes_inset,
        raw_axes_bbox.y0 + axes_inset,
        raw_axes_bbox.x1 - axes_inset,
        raw_axes_bbox.y1 - axes_inset,
    )

    segments = []
    marker_boxes = []
    field = spec["field"]
    for level in LEVELS:
        selected = [row for row in rows if row["level"] == level]
        points = np.asarray(
            [
                axis.transData.transform((row["qos_s"], row[field]))
                for row in selected
            ],
            dtype=float,
        )
        segments.extend(zip(points[:-1], points[1:]))
        for point, row in zip(points, selected):
            radius = (3.2 if _infeasible(row) else 2.8) * px_per_pt
            marker_boxes.append(
                Bbox.from_extents(
                    point[0] - radius,
                    point[1] - radius,
                    point[0] + radius,
                    point[1] + radius,
                )
            )

    lower, upper = axis.get_ylim()
    reference_segments = [
        (
            np.asarray(axis.transData.transform((5.0, lower)), dtype=float),
            np.asarray(axis.transData.transform((5.0, upper)), dtype=float),
        )
    ]
    if spec["field"] == "cmax_s":
        reference_segments.append(
            (
                np.asarray(axis.transData.transform((1.5, 1.5)), dtype=float),
                np.asarray(axis.transData.transform((10.5, 10.5)), dtype=float),
            )
        )
    segments.extend(reference_segments)

    placed: list[Bbox] = []
    for level in LEVELS:
        selected = [row for row in rows if row["level"] == level]
        candidates = _candidate_offsets(spec["offsets"][level])
        for row in selected:
            value = float(row[field])
            point = (float(row["qos_s"]), value)
            label = _value_label(value)
            best = None
            for order, (dx, dy, ha, va) in enumerate(candidates):
                artist = axis.annotate(
                    label,
                    xy=point,
                    xytext=(dx, dy),
                    textcoords="offset points",
                    ha=ha,
                    va=va,
                    color=LEVEL_COLORS[level],
                    fontsize=5.4,
                    fontweight="normal",
                    zorder=11,
                )
                raw = artist.get_window_extent(renderer)
                artist.remove()
                padded = raw.expanded(
                    1.0 + 2.0 * text_pad / max(raw.width, 1.0),
                    1.0 + 2.0 * text_pad / max(raw.height, 1.0),
                )
                line_padded = raw.expanded(
                    1.0 + 2.0 * line_pad / max(raw.width, 1.0),
                    1.0 + 2.0 * line_pad / max(raw.height, 1.0),
                )
                outside = not axes_bbox.contains(
                    padded.x0,
                    padded.y0,
                ) or not axes_bbox.contains(padded.x1, padded.y1)
                text_hits = sum(padded.overlaps(other) for other in placed)
                line_hits = sum(
                    _segment_intersects_bbox(start, end, line_padded)
                    for start, end in segments
                )
                marker_hits = sum(padded.overlaps(other) for other in marker_boxes)
                score = (
                    (1000 if outside else 0)
                    + 100 * text_hits
                    + 20 * line_hits
                    + 8 * marker_hits
                    + 0.02 * (dx * dx + dy * dy)
                    + order * 0.001
                )
                if best is None or score < best[0]:
                    best = (score, (dx, dy, ha, va), padded)
                if score < 0.02 * (dx * dx + dy * dy) + order * 0.001 + 1e-9:
                    break
            _, (dx, dy, ha, va), padded = best
            axis.annotate(
                label,
                xy=point,
                xytext=(dx, dy),
                textcoords="offset points",
                ha=ha,
                va=va,
                color=LEVEL_COLORS[level],
                fontsize=5.4,
                fontweight="normal",
                zorder=11,
            )
            placed.append(padded)


def _plot(rows: list[dict], metric: str) -> Path:
    spec = _metric_spec(metric)
    field = spec["field"]

    figure, axis = plt.subplots(1, 1, figsize=(89 / 25.4, 2.95))
    figure.subplots_adjust(left=0.155, right=0.965, bottom=0.18, top=0.87)
    axis.set_xlim(1.5, 10.5)
    axis.set_xticks(QOS_VALUES)
    axis.set_xlabel(r"Contiguous-outage budget $Q$ (s)", labelpad=2.0)
    axis.set_ylabel(
        spec["ylabel"],
        labelpad=3.0,
        fontsize=spec["ylabel_size"],
    )
    axis.grid(False)
    for side in ("left", "right", "bottom", "top"):
        axis.spines[side].set_visible(True)
        axis.spines[side].set_linewidth(0.65)

    lower, upper = _y_limits(rows, metric, field)
    axis.set_ylim(lower, upper)
    if metric == "outage_peak":
        axis.set_yticks([0.0, 2.0, 4.0, 6.0, 8.0, 10.0])
    else:
        axis.set_yticks(np.linspace(lower, upper, 6))
    axis.axvline(
        5.0,
        color=QOS_LINE_COLOR,
        linewidth=0.65,
        linestyle=QOS_LINE_STYLE,
        zorder=1.5,
    )
    if metric == "outage_peak":
        axis.plot(
            [0.0, 10.5],
            [0.0, 10.5],
            color=QOS_LINE_COLOR,
            linewidth=0.65,
            linestyle=QOS_LINE_STYLE,
            zorder=1.5,
        )

    level_handles = {}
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
        level_handles[level] = Line2D(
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
    _place_value_annotations(figure, axis, rows, spec)
    for row in rows:
        if _infeasible(row):
            axis.plot(
                float(row["qos_s"]),
                float(row[field]),
                marker="x",
                markersize=5.4,
                markeredgewidth=1.05,
                color=INFEASIBLE_COLOR,
                linestyle="none",
                zorder=12,
            )

    infeasible_handle = _status_handle(
        marker="x",
        color=INFEASIBLE_COLOR,
        label="Infeasible (peak > Q)",
    )
    if metric == "outage_peak":
        boundary_handle = _status_handle(
            color=QOS_LINE_COLOR,
            linestyle=QOS_LINE_STYLE,
            linewidth=0.65,
            label="QoS limit y = Q",
        )
    else:
        boundary_handle = _status_handle()
    blank_handle = _status_handle()
    # Legend columns are filled top-to-bottom: top row shows the three
    # data levels, while the second row explains infeasibility and y = Q.
    handles = [
        level_handles["low"],
        infeasible_handle,
        level_handles["medium"],
        boundary_handle,
        level_handles["high"],
        blank_handle,
    ]

    legend = figure.legend(
        handles=handles,
        loc="upper right",
        bbox_to_anchor=(0.965, 0.985),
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
        for metric in METRICS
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
