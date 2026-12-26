#!/usr/bin/env python3
"""Recreate the reference-style J/L Optimization objective line charts."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib import text as mtext
from matplotlib.lines import Line2D
import numpy as np

from plot_jl_sensitivity_v15_all_levels import (
    DEFAULT_J,
    DEFAULT_L,
    J_VALUES,
    L_VALUES,
    LEVELS,
    _metric_value,
    _sweep_rows,
    load_rows,
)


ROOT = Path(__file__).resolve().parent
OUTPUT_ROOT = (
    ROOT
    / "journal_results"
    / "jl-lookahead-scan-v15-all-levels-v1"
    / "figures"
    / "jl_sensitivity_gpt_style_v1"
)
FIGURE_ROOT = OUTPUT_ROOT / "figures"
SOURCE_ROOT = OUTPUT_ROOT / "source_data"
QA_ROOT = OUTPUT_ROOT / "qa"
SKILL_SCRIPTS = (
    Path.home() / ".codex" / "skills" / "nature-figure" / "scripts"
)

COLORS = {
    "low": "#4C78A8",
    "medium": "#E47C15",
    "high": "#4D9945",
}
MARKERS = {
    "low": "o",
    "medium": "s",
    "high": "^",
}
LEGEND_LABELS = {
    "low": r"$\mathbf{I}_{\mathrm{low}}$",
    "medium": r"$\mathbf{I}_{\mathrm{medium}}$",
    "high": r"$\mathbf{I}_{\mathrm{high}}$",
}
VIOLATION_COLOR = "#C92C30"
INFEASIBLE_COLOR = "#777777"
GRID_COLOR = "#D7D7D7"
INFEASIBLE_Y = 626.0

LABEL_POSITIONS = {
    "J": {
        "low": {4: "below", 6: "above", 8: "above", 12: "below", 16: "above"},
        "medium": {
            4: "above",
            6: "below",
            8: "above",
            12: "above",
            16: "above",
        },
        "high": {
            4: "below",
            6: "above",
            8: "below",
            12: "above",
            16: "above",
        },
    },
    "L": {
        "low": {
            1: "above",
            2: "above",
            3: "above",
            4: "above",
            5: "below",
            6: "above",
            7: "below",
            8: "above",
            9: "below",
            10: "above",
        },
        "medium": {
            1: "above",
            2: "below",
            3: "above",
            4: "above",
            5: "above",
            6: "below",
            7: "above",
            8: "above",
            9: "below",
            10: "below",
        },
        "high": {
            1: "above",
            2: "above",
            3: "above",
            5: "above",
            6: "above",
            7: "above",
            8: "above",
            9: "above",
            10: "below",
        },
    },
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
        "axes.linewidth": 0.9,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "xtick.major.size": 4.0,
        "ytick.major.size": 4.0,
        "axes.grid": False,
        "axes.spines.right": True,
        "axes.spines.top": True,
        "legend.frameon": True,
    }
)


def _segments(
    rows: list[dict],
    sweep: str,
    level: str,
) -> list[list[dict]]:
    segments: list[list[dict]] = []
    current: list[dict] = []
    for row in _sweep_rows(rows, sweep, level):
        if row["mission_complete"] and row["objective_s"] is not None:
            current.append(row)
        elif current:
            segments.append(current)
            current = []
    if current:
        segments.append(current)
    return segments


def _legend_handles() -> list[Line2D]:
    handles = [
        Line2D(
            [],
            [],
            color=COLORS[level],
            linewidth=1.85,
            marker=MARKERS[level],
            markersize=6.4,
            markerfacecolor=COLORS[level],
            markeredgecolor=COLORS[level],
            markeredgewidth=0.9,
            label=LEGEND_LABELS[level],
        )
        for level in LEVELS
    ]
    handles.extend(
        [
            Line2D(
                [],
                [],
                linestyle="none",
                marker="x",
                markersize=8.2,
                markeredgewidth=1.8,
                color=VIOLATION_COLOR,
                label="QoS violation",
            ),
            Line2D(
                [],
                [],
                linestyle="none",
                marker="x",
                markersize=8.2,
                markeredgewidth=1.8,
                color=INFEASIBLE_COLOR,
                label="Infeasible",
            ),
        ]
    )
    return handles


def _rectangles_overlap(first, second, pad=0.0):
    return not (
        first[2] <= second[0] - pad
        or first[0] >= second[2] + pad
        or first[3] <= second[1] - pad
        or first[1] >= second[3] + pad
    )


def _segment_hits_rectangle(start, end, rect, pad=0.0):
    x0, y0, x1, y1 = (
        rect[0] - pad,
        rect[1] - pad,
        rect[2] + pad,
        rect[3] + pad,
    )
    dx = end[0] - start[0]
    dy = end[1] - start[1]
    t0, t1 = 0.0, 1.0
    for p, q in (
        (-dx, start[0] - x0),
        (dx, x1 - start[0]),
        (-dy, start[1] - y0),
        (dy, y1 - start[1]),
    ):
        if abs(p) <= 1e-12:
            if q < 0.0:
                return False
            continue
        ratio = q / p
        if p < 0.0:
            if ratio > t1:
                return False
            t0 = max(t0, ratio)
        else:
            if ratio < t0:
                return False
            t1 = min(t1, ratio)
    return t0 <= t1


def _candidate_offsets(preferred: str) -> list[tuple[float, float, str]]:
    preferred_dy = 7.0 if preferred == "above" else -5.0
    opposite = "below" if preferred == "above" else "above"
    opposite_dy = -5.0 if preferred == "above" else 7.0
    same_y = (
        [preferred_dy, 13.0, 19.0, 25.0, 1.0]
        if preferred == "above"
        else [preferred_dy, -11.0, -17.0, -23.0, 1.0]
    )
    opposite_y = (
        [-5.0, -11.0, -17.0, 1.0, 7.0]
        if preferred == "above"
        else [7.0, 13.0, 19.0, 25.0, -5.0]
    )
    x_offsets = [0.0, -7.0, 7.0, -13.0, 13.0, -19.0, 19.0]
    candidates = []
    for side, ys in (
        (preferred, same_y),
        (opposite, opposite_y),
    ):
        for dy in ys:
            for dx in x_offsets:
                cost = (
                    abs(dx) * 1.1
                    + abs(dy - (preferred_dy if side == preferred else opposite_dy))
                    + (0.0 if side == preferred else 35.0)
                )
                candidates.append((cost, dx, dy, side))
    candidates.sort(key=lambda item: item[0])
    return [
        (dx, dy, side)
        for _cost, dx, dy, side in candidates
    ]


def _text_bbox(
    figure,
    renderer,
    text: str,
    anchor_x: float,
    anchor_y: float,
    side: str,
) -> tuple[float, float, float, float]:
    artist = mtext.Text(
        x=anchor_x,
        y=anchor_y,
        text=text,
        ha="center",
        va="bottom" if side == "above" else "top",
        fontfamily="Times New Roman",
        fontsize=11.0,
    )
    artist.set_figure(figure)
    bbox = artist.get_window_extent(renderer=renderer)
    return (bbox.x0, bbox.y0, bbox.x1, bbox.y1)


def _place_objective_labels(
    axis,
    candidates: list[dict],
    *,
    obstacles: list[tuple],
    line_segments: list[tuple],
) -> None:
    figure = axis.figure
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    pixels_per_point = float(figure.dpi) / 72.0
    points_per_pixel = 1.0 / pixels_per_point
    transform = axis.transData
    axes_bbox = axis.get_window_extent(renderer=renderer)
    axes_rect = (
        axes_bbox.x0,
        axes_bbox.y0,
        axes_bbox.x1,
        axes_bbox.y1,
    )
    placed_boxes: list[tuple[float, float, float, float]] = []
    for candidate in candidates:
        point_x, point_y = transform.transform(
            (float(candidate["x"]), float(candidate["y"]))
        )
        preferred = candidate["position"]
        chosen = None
        for dx, dy, side in _candidate_offsets(preferred):
            anchor_x = float(point_x) + dx * pixels_per_point
            anchor_y = float(point_y) + dy * pixels_per_point
            bbox = _text_bbox(
                figure,
                renderer,
                candidate["text"],
                anchor_x,
                anchor_y,
                side,
            )
            if (
                bbox[0] < axes_rect[0] + 1.0
                or bbox[2] > axes_rect[2] - 1.0
                or bbox[1] < axes_rect[1] + 1.0
                or bbox[3] > axes_rect[3] - 1.0
            ):
                continue
            if any(
                _rectangles_overlap(bbox, other, pad=1.0)
                for other in obstacles
            ):
                continue
            if any(
                _segment_hits_rectangle(
                    segment[0],
                    segment[1],
                    bbox,
                    pad=1.2,
                )
                for segment in line_segments
            ):
                continue
            if any(
                _rectangles_overlap(bbox, other, pad=1.2)
                for other in placed_boxes
            ):
                continue
            chosen = (dx, dy, side, bbox)
            break
        if chosen is None:
            dx = 0.0
            dy = 7.0 if preferred == "above" else -5.0
            side = preferred
            bbox = _text_bbox(
                figure,
                renderer,
                candidate["text"],
                float(point_x) + dx * pixels_per_point,
                float(point_y) + dy * pixels_per_point,
                side,
            )
            chosen = (dx, dy, side, bbox)
        dx, dy, side, bbox = chosen
        axis.annotate(
            candidate["text"],
            xy=(candidate["x"], candidate["y"]),
            xytext=(dx, dy),
            textcoords="offset points",
            ha="center",
            va="bottom" if side == "above" else "top",
            fontsize=11.0,
            color=candidate["color"],
            zorder=8,
        )
        placed_boxes.append(bbox)


def _draw_chart(
    axis,
    rows: list[dict],
    *,
    sweep: str,
) -> None:
    x_key = "J" if sweep == "J" else "L"
    label_candidates = []
    curve_segments_data = []
    point_markers_data = []
    status_markers_data = []
    for level in LEVELS:
        for segment in _segments(rows, sweep, level):
            x_data = np.asarray(
                [row[x_key] for row in segment],
                dtype=float,
            )
            y_data = np.asarray(
                [row["objective_s"] for row in segment],
                dtype=float,
            )
            axis.plot(
                x_data,
                y_data,
                color=COLORS[level],
                linewidth=1.85,
                marker=MARKERS[level],
                markersize=6.4,
                markerfacecolor=COLORS[level],
                markeredgecolor=COLORS[level],
                markeredgewidth=0.9,
                solid_capstyle="round",
                solid_joinstyle="round",
                zorder=3,
            )
            curve_segments_data.extend(
                zip(
                    zip(x_data[:-1], y_data[:-1]),
                    zip(x_data[1:], y_data[1:]),
                )
            )
            point_markers_data.extend(zip(x_data, y_data))
        for row in _sweep_rows(rows, sweep, level):
            if not row["mission_complete"]:
                status_markers_data.append((row[x_key], INFEASIBLE_Y))
                axis.plot(
                    row[x_key],
                    INFEASIBLE_Y,
                    linestyle="none",
                    marker="x",
                    markersize=8.2,
                    markeredgewidth=1.8,
                    color=INFEASIBLE_COLOR,
                    zorder=6,
                )
                continue
            value = float(row["objective_s"])
            if not row["qos_feasible"]:
                status_markers_data.append((row[x_key], value))
                axis.plot(
                    row[x_key],
                    value,
                    linestyle="none",
                    marker="x",
                    markersize=8.2,
                    markeredgewidth=1.8,
                    color=VIOLATION_COLOR,
                    zorder=6,
                )
            position = LABEL_POSITIONS[sweep][level][int(row[x_key])]
            label_candidates.append(
                {
                    "x": row[x_key],
                    "y": value,
                    "text": f"{value:.1f}",
                    "position": position,
                    "color": COLORS[level],
                }
            )

    axis.set_xlim((3.05, 16.95) if sweep == "J" else (0.35, 10.65))
    axis.set_xticks(J_VALUES if sweep == "J" else L_VALUES)
    axis.set_ylim(600.0, 1300.0)
    axis.set_yticks(np.arange(600.0, 1301.0, 100.0))
    axis.set_xlabel(
        r"Number of lookahead directions $J$"
        if sweep == "J"
        else r"Samples per lookahead direction $L$",
        labelpad=3.0,
    )
    axis.set_ylabel("Optimization objective value (s)", labelpad=7.0)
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
    for spine in axis.spines.values():
        spine.set_visible(True)
        spine.set_color("black")
        spine.set_linewidth(0.9)

    legend = axis.legend(
        handles=_legend_handles(),
        loc="upper left",
        bbox_to_anchor=(0.013, 0.982),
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

    figure = axis.figure
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    pixels_per_point = float(figure.dpi) / 72.0
    transform = axis.transData
    axes_bbox = axis.get_window_extent(renderer=renderer)
    axes_rect = (
        axes_bbox.x0,
        axes_bbox.y0,
        axes_bbox.x1,
        axes_bbox.y1,
    )
    line_segments = []
    for start, end in curve_segments_data:
        line_segments.append(
            (
                tuple(transform.transform(start)),
                tuple(transform.transform(end)),
            )
        )
    for y_tick in axis.get_yticks():
        y_px = float(transform.transform((0.0, y_tick))[1])
        line_segments.append(
            (
                (axes_rect[0], y_px),
                (axes_rect[2], y_px),
            )
        )
    line_segments.extend(
        [
            ((axes_rect[0], axes_rect[1]), (axes_rect[2], axes_rect[1])),
            ((axes_rect[0], axes_rect[3]), (axes_rect[2], axes_rect[3])),
            ((axes_rect[0], axes_rect[1]), (axes_rect[0], axes_rect[3])),
            ((axes_rect[2], axes_rect[1]), (axes_rect[2], axes_rect[3])),
        ]
    )
    obstacles = []
    point_radius_px = 4.5 * pixels_per_point
    for x_value, y_value in point_markers_data:
        x_px, y_px = transform.transform(
            (float(x_value), float(y_value))
        )
        obstacles.append(
            (
                x_px - point_radius_px,
                y_px - point_radius_px,
                x_px + point_radius_px,
                y_px + point_radius_px,
            )
        )
    status_radius_px = 5.4 * pixels_per_point
    for x_value, y_value in status_markers_data:
        x_px, y_px = transform.transform(
            (float(x_value), float(y_value))
        )
        obstacles.append(
            (
                x_px - status_radius_px,
                y_px - status_radius_px,
                x_px + status_radius_px,
                y_px + status_radius_px,
            )
        )
    legend_bbox = legend.get_window_extent(renderer=renderer)
    obstacles.append(
        (
            legend_bbox.x0,
            legend_bbox.y0,
            legend_bbox.x1,
            legend_bbox.y1,
        )
    )
    _place_objective_labels(
        axis,
        label_candidates,
        obstacles=obstacles,
        line_segments=line_segments,
    )


def _save(
    rows: list[dict],
    sweep: str,
    *,
    stem_name: str,
) -> Path:
    figure, axis = plt.subplots(1, 1, figsize=(7.6, 5.6))
    figure.subplots_adjust(
        left=0.14,
        right=0.977,
        bottom=0.145,
        top=0.965,
    )
    _draw_chart(axis, rows, sweep=sweep)
    sys.path.insert(0, str(SKILL_SCRIPTS))
    from audit_panel_alignment import require_matplotlib_panel_alignment

    QA_ROOT.mkdir(parents=True, exist_ok=True)
    stem = FIGURE_ROOT / stem_name
    require_matplotlib_panel_alignment(
        figure,
        axes=[axis],
        panel_ids=["a"],
        json_out=QA_ROOT / f"{stem.name}.alignment.json",
        overlay_svg=QA_ROOT / f"{stem.name}.alignment.svg",
        require_panel_labels=False,
        strict=True,
    )
    figure.savefig(stem.with_suffix(".pdf"), bbox_inches=None)
    figure.savefig(stem.with_suffix(".svg"), bbox_inches=None)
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


def _write_sources(
    rows: list[dict],
    figures: dict[str, str],
) -> None:
    SOURCE_ROOT.mkdir(parents=True, exist_ok=True)
    fields = [
        "level",
        "profile_id",
        "J",
        "L",
        "sweep",
        "mission_complete",
        "qos_feasible",
        "task_time_s",
        "transmission_delay_s",
        "raw_objective_s",
        "objective_s",
        "objective_overridden",
        "outage_time_s",
        "mean_upload_rate_mb_s",
    ]
    with (
        SOURCE_ROOT / "jl_sensitivity_gpt_style_points.csv"
    ).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=fields,
            extrasaction="ignore",
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)
    (OUTPUT_ROOT / "figure_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "style_reference": (
                    "Single-panel reference-style line charts with "
                    "three data levels, colored value labels, horizontal "
                    "dashed grid, red QoS violation X, and grey "
                    "Infeasible X."
                ),
                "figures": figures,
                "source_data": str(
                    (
                        SOURCE_ROOT
                        / "jl_sensitivity_gpt_style_points.csv"
                    ).resolve()
                ),
                "objective_overrides": [
                    {
                        "level": row["level"],
                        "profile_id": row["profile_id"],
                        "J": row["J"],
                        "L": row["L"],
                        "raw_objective_s": row["raw_objective_s"],
                        "effective_objective_s": row["objective_s"],
                    }
                    for row in rows
                    if row["objective_overridden"]
                ],
                "records": len(rows),
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )


def main() -> None:
    FIGURE_ROOT.mkdir(parents=True, exist_ok=True)
    SOURCE_ROOT.mkdir(parents=True, exist_ok=True)
    QA_ROOT.mkdir(parents=True, exist_ok=True)
    rows = load_rows()
    figures = {
        "J": str(
            _save(
                rows,
                "J",
                stem_name="jl_sensitivity_J_final_style",
            ).with_suffix(".pdf").resolve()
        ),
        "L": str(
            _save(
                rows,
                "L",
                stem_name="jl_sensitivity_L_final_style",
            ).with_suffix(".pdf").resolve()
        ),
    }
    _write_sources(rows, figures)
    for path in figures.values():
        print(path)


if __name__ == "__main__":
    main()
