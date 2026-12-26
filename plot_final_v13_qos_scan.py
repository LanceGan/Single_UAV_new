#!/usr/bin/env python3
"""Plot the current v15 DRM-HO QoS-budget sweep.

The Q=2,4,6,8,10 observations come from the dedicated v15 1000-episode
Lookahead-On scan.  Q=5 reuses the current paper's mixed-mode v15 E2E
DRM-HO result (Low/Medium Lookahead-On, High Lookahead-Off).  Keeping those
sources explicit prevents archived v13 scan data from entering the figure.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.transforms import Bbox
import numpy as np


ROOT = Path(__file__).resolve().parent
FINAL_ROOT = ROOT / "journal_results" / "e5-final-v13-all-results-v1"
SCAN_ROOT = (
    ROOT
    / "journal_results"
    / "e5-official-v15-drm-qos-scan-1000ep-v1"
)
REFERENCE_ROOT = (
    ROOT
    / "journal_results"
    / "e5-official-v15-e2e-v14-baseline-orders-v1"
)
FIGURE_ROOT = FINAL_ROOT / "figures" / "final_plot_v1" / "qos_scan"
SOURCE_ROOT = FINAL_ROOT / "source_data" / "final_plot_v1"
QA_ROOT = FINAL_ROOT / "qa" / "final_plot_v1" / "qos_scan"
SKILL_SCRIPTS = Path.home() / ".codex" / "skills" / "nature-figure" / "scripts"

QOS_VALUES = (2.0, 4.0, 5.0, 6.0, 8.0, 10.0)
SCAN_VALUES = (2.0, 4.0, 6.0, 8.0, 10.0)
METRICS = ("task_time", "transmission_delay", "outage_peak")
LEVELS = ("low", "medium", "high")
LEVEL_LABELS = {
    "low": r"$\mathbf{I}^{\mathrm{low}}$",
    "medium": r"$\mathbf{I}^{\mathrm{medium}}$",
    "high": r"$\mathbf{I}^{\mathrm{high}}$",
}
LEVEL_COLORS = {
    "low": "#202020",
    "medium": "#C2185B",
    "high": "#1565C0",
}
LEVEL_MARKERS = {"low": "o", "medium": "s", "high": "^"}
INFEASIBLE_COLOR = "#111111"
GRID_COLOR = "#D7D7D7"
STYLE_WIDTH_IN = 7.6
STYLE_HEIGHT_IN = 5.6
STYLE_LINE_WIDTH = 1.85
STYLE_MARKER_SIZE = 6.4
STYLE_MARKER_EDGE_WIDTH = 0.9
STYLE_VALUE_FONT_SIZE = 11.0
REFERENCE_LOOKAHEAD_MODE = {
    "low": "Lookahead-On",
    "medium": "Lookahead-On",
    "high": "Lookahead-Off",
}

mpl.rcParams.update(
    {
        "font.family": ["Times New Roman", "Times", "DejaVu Serif"],
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "mathtext.fontset": "stix",
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.size": 14.0,
        "axes.labelsize": 17.0,
        "xtick.labelsize": 14.0,
        "ytick.labelsize": 14.0,
        "axes.spines.right": True,
        "axes.spines.top": True,
        "axes.linewidth": 0.9,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "xtick.major.size": 4.0,
        "ytick.major.size": 4.0,
        "axes.grid": False,
        "legend.frameon": True,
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
            "task_time_s": float(row["task_time_s"]),
            "transmission_delay_s": float(
                row["transmission_delay_s"]
            ),
            "cmax_s": float(row["outage_time_s"]),
            "mission_complete": row["mission_complete"] == "True",
            "qos_feasible": row["qos_feasible"] == "True",
            "source_episode": int(row["eval_best_episode"]),
            "source_kind": "1000ep_qos_scan_v15_lookahead_on",
            "lookahead_mode": "Lookahead-On",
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
    summary_path = REFERENCE_ROOT / "summary.json"
    payload = _read_json(summary_path)
    selection = payload.get("drm_ho_selection") or {}
    if selection != REFERENCE_LOOKAHEAD_MODE:
        raise ValueError(
            "current E2E DRM-HO Lookahead selection drifted: "
            f"{selection!r} != {REFERENCE_LOOKAHEAD_MODE!r}"
        )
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
            "cmax_s": float(record["max_contiguous_outage_s"]),
            "mission_complete": bool(record["mission_complete"]),
            "qos_feasible": bool(record["qos_feasible"]),
            "source_episode": None,
            "source_kind": "current_v15_mixed_e2e",
            "lookahead_mode": REFERENCE_LOOKAHEAD_MODE[level],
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
            "ylabel": "Mission Completion Time (s)",
            "ylim": (480.0, 740.0),
            "yticks": [480.0, 560.0, 640.0, 720.0],
            "legend_loc": "upper right",
            "legend_anchor": (0.985, 0.56),
            "offsets": {
                "low": (0.0, 8.0, "center", "bottom"),
                "medium": (0.0, -9.0, "center", "top"),
                "high": (0.0, 8.0, "center", "bottom"),
            },
        }
    if metric == "transmission_delay":
        return {
            "field": "transmission_delay_s",
            "ylabel": "Transmission Delay (s)",
            "ylim": (80.0, 420.0),
            "yticks": [80.0, 160.0, 240.0, 320.0, 400.0],
            "legend_loc": "upper left",
            "legend_anchor": (0.013, 0.42),
            "offsets": {
                "low": (0.0, 8.0, "center", "bottom"),
                "medium": (0.0, 8.0, "center", "bottom"),
                "high": (0.0, 8.0, "center", "bottom"),
            },
        }
    if metric == "outage_peak":
        return {
            "field": "cmax_s",
            "ylabel": "Peak continuous G2A outage time (s)",
            "ylim": (0.0, 10.5),
            "yticks": [0.0, 2.0, 4.0, 6.0, 8.0, 10.0],
            "legend_loc": "upper left",
            "legend_anchor": (0.013, 0.93),
            "offsets": {
                "low": (0.0, 8.0, "center", "bottom"),
                "medium": (0.0, -9.0, "center", "top"),
                "high": (0.0, 8.0, "center", "bottom"),
            },
        }
    raise ValueError(metric)


def _infeasible(row: dict) -> bool:
    return not bool(row["qos_feasible"])


def _value_label(value: float) -> str:
    return f"{float(value):.1f}"


def _y_limits(rows: list[dict], metric: str, field: str) -> tuple[float, float]:
    del rows, field
    return _metric_spec(metric)["ylim"]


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
        markersize=8.2 if marker else 0.0,
        markeredgewidth=1.8 if marker else 0.0,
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
        (0.0, 10.0, "center", "bottom"),
        (0.0, -11.0, "center", "top"),
        (9.0, 9.0, "left", "bottom"),
        (14.0, 3.0, "left", "bottom"),
        (-9.0, 9.0, "right", "bottom"),
        (9.0, -10.0, "left", "top"),
        (-9.0, -10.0, "right", "top"),
        (14.0, 0.0, "left", "center"),
        (18.0, 0.0, "left", "center"),
        (-14.0, 0.0, "right", "center"),
        (10.0, -14.0, "left", "top"),
        (0.0, 19.0, "center", "bottom"),
        (0.0, -20.0, "center", "top"),
        (14.0, 15.0, "left", "bottom"),
        (-14.0, 15.0, "right", "bottom"),
        (14.0, -16.0, "left", "top"),
        (-14.0, -16.0, "right", "top"),
        (23.0, 7.0, "left", "bottom"),
        (-23.0, 7.0, "right", "bottom"),
        (23.0, -8.0, "left", "top"),
        (-23.0, -8.0, "right", "top"),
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
    text_pad = 1.5 * px_per_pt
    line_pad = 1.8 * px_per_pt
    raw_axes_bbox = axis.get_window_extent(renderer)
    axes_inset = 1.8 * px_per_pt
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
            radius = (5.6 if _infeasible(row) else 4.8) * px_per_pt
            marker_boxes.append(
                Bbox.from_extents(
                    point[0] - radius,
                    point[1] - radius,
                    point[0] + radius,
                    point[1] + radius,
                )
            )
    for y_tick in axis.get_yticks():
        y_pixel = float(
            axis.transData.transform((QOS_VALUES[0], y_tick))[1]
        )
        segments.append(
            (
                np.asarray([raw_axes_bbox.x0, y_pixel]),
                np.asarray([raw_axes_bbox.x1, y_pixel]),
            )
        )

    placed: list[Bbox] = []
    legend = axis.get_legend()
    if legend is not None:
        placed.append(legend.get_window_extent(renderer).expanded(1.04, 1.12))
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
                    fontsize=STYLE_VALUE_FONT_SIZE,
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
                    (10000 if outside else 0)
                    + 1000 * text_hits
                    + 200 * line_hits
                    + 50 * marker_hits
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
                fontsize=STYLE_VALUE_FONT_SIZE,
                fontweight="normal",
                zorder=11,
            )
            placed.append(padded)


def _plot(rows: list[dict], metric: str) -> Path:
    spec = _metric_spec(metric)
    field = spec["field"]

    figure, axis = plt.subplots(
        1,
        1,
        figsize=(STYLE_WIDTH_IN, STYLE_HEIGHT_IN),
    )
    figure.subplots_adjust(
        left=0.145,
        right=0.977,
        bottom=0.145,
        top=0.965,
    )
    axis.set_xlim(1.35, 10.65)
    axis.set_xticks(QOS_VALUES)
    axis.set_xlabel(
        "Maximum allowable continuous outage time (s)",
        labelpad=3.0,
    )
    axis.set_ylabel(
        spec["ylabel"],
        labelpad=7.0,
    )
    axis.set_axisbelow(True)
    axis.grid(
        axis="y",
        linestyle="--",
        color=GRID_COLOR,
        linewidth=0.65,
        zorder=0.5,
    )
    axis.tick_params(
        axis="both",
        which="major",
        direction="out",
        length=4.0,
        width=0.8,
        pad=2.0,
        top=False,
        right=False,
    )
    for side in ("left", "right", "bottom", "top"):
        axis.spines[side].set_visible(True)
        axis.spines[side].set_color("black")
        axis.spines[side].set_linewidth(0.9)

    lower, upper = _y_limits(rows, metric, field)
    axis.set_ylim(lower, upper)
    axis.set_yticks(spec["yticks"])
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
            markersize=STYLE_MARKER_SIZE,
            markerfacecolor=LEVEL_COLORS[level],
            markeredgecolor=LEVEL_COLORS[level],
            markeredgewidth=STYLE_MARKER_EDGE_WIDTH,
            linewidth=STYLE_LINE_WIDTH,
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
            markerfacecolor=LEVEL_COLORS[level],
            markeredgecolor=LEVEL_COLORS[level],
            markeredgewidth=STYLE_MARKER_EDGE_WIDTH,
            markersize=STYLE_MARKER_SIZE,
            linewidth=STYLE_LINE_WIDTH,
            label=LEVEL_LABELS[level],
        )
    infeasible_handle = _status_handle(
        marker="x",
        color=INFEASIBLE_COLOR,
        label="QoS violation",
    )
    blank_handle = Line2D(
        [],
        [],
        linestyle="none",
        marker="",
        alpha=0.0,
        label="",
    )
    # Match the reference layout: the three data levels occupy the left
    # column, while the QoS status entry occupies the right column.
    handles = [
        level_handles["low"],
        level_handles["medium"],
        level_handles["high"],
        infeasible_handle,
        blank_handle,
        blank_handle,
    ]

    legend = axis.legend(
        handles=handles,
        loc=spec["legend_loc"],
        bbox_to_anchor=spec["legend_anchor"],
        borderaxespad=0.0,
        ncol=2,
        frameon=True,
        fancybox=False,
        framealpha=1.0,
        facecolor="white",
        edgecolor="#B8B8B8",
        handlelength=1.7,
        handletextpad=0.45,
        columnspacing=1.35,
        borderpad=0.35,
        labelspacing=0.22,
        fontsize=11.0,
    )
    legend.get_frame().set_linewidth(0.65)
    legend.set_zorder(20)

    _place_value_annotations(figure, axis, rows, spec)
    for row in rows:
        if _infeasible(row):
            axis.plot(
                float(row["qos_s"]),
                float(row[field]),
                marker="x",
                markersize=8.2,
                markeredgewidth=1.8,
                color=INFEASIBLE_COLOR,
                linestyle="none",
                zorder=12,
            )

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
        bbox_inches=None,
    )
    figure.savefig(
        stem.with_suffix(".svg"),
        bbox_inches=None,
    )
    figure.savefig(
        stem.with_suffix(".png"),
        dpi=300,
        bbox_inches=None,
    )
    figure.savefig(
        stem.with_suffix(".tiff"),
        dpi=600,
        bbox_inches=None,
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
        "schema_version": 3,
        "method": "DRM-HO",
        "qos_values_s": list(QOS_VALUES),
        "reference_qos_s": 5.0,
        "figure_style": {
            "reference": "jl_sensitivity_gpt_style_v1",
            "size_in": [STYLE_WIDTH_IN, STYLE_HEIGHT_IN],
            "palette": LEVEL_COLORS,
            "violation_color": INFEASIBLE_COLOR,
            "grid_axis": "y",
            "grid_style": "dashed",
            "legend_positions": {
                "task_time": "inside right data gap",
                "transmission_delay": "inside left data gap",
                "outage_peak": "inside upper left",
            },
        },
        "source_policy": {
            "q2_q4_q6_q8_q10": (
                "Dedicated v15 1000-episode DRM-HO QoS scan, "
                "Lookahead-On (J=8, L=5), eval-best checkpoints."
            ),
            "q5": (
                "Current paper mixed-mode v15 E2E DRM-HO result "
                "(Low/Medium Lookahead-On; High Lookahead-Off)."
            ),
        },
        "source_files": {
            "scan_summary": str((SCAN_ROOT / "scan_summary.csv").resolve()),
            "reference_summary": str(
                (REFERENCE_ROOT / "summary.json").resolve()
            ),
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
