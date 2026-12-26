#!/usr/bin/env python3
"""Plot grouped-bar Low/Medium/High J/L sensitivity scans."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator
import numpy as np

from plot_jl_sensitivity_v15_all_levels import (
    DEFAULT_J,
    DEFAULT_L,
    INFEASIBLE_COLOR,
    INK,
    J_VALUES,
    L_VALUES,
    LEVEL_COLORS,
    LEVEL_LABELS,
    LEVELS,
    ROOT,
    _metric_value,
    _sweep_rows,
    load_rows,
)


OUTPUT_ROOT = (
    ROOT
    / "journal_results"
    / "jl-lookahead-scan-v15-all-levels-v1"
    / "figures"
    / "jl_sensitivity_all_levels_bars_v2"
)
FIGURE_ROOT = OUTPUT_ROOT / "figures"
QA_ROOT = OUTPUT_ROOT / "qa"
SOURCE_DATA = (
    ROOT
    / "journal_results"
    / "jl-lookahead-scan-v15-all-levels-v1"
    / "figures"
    / "jl_sensitivity_all_levels_v1"
    / "source_data"
    / "jl_sensitivity_all_levels_points.csv"
)
SKILL_SCRIPTS = (
    Path.home() / ".codex" / "skills" / "nature-figure" / "scripts"
)

BAR_WIDTH = 0.32
BAR_OFFSETS = {
    "low": -BAR_WIDTH,
    "medium": 0.0,
    "high": BAR_WIDTH,
}
VALUE_LABEL_FONT_PT = 5.2
VALUE_LABEL_BASE_GAP_PT = 3.0
VALUE_LABEL_GAP_PT = 1.4
VALUE_LABEL_HEIGHT_PT = 6.2
VIOLATION_COLOR = "#D32F2F"

BAR_METRICS = {
    ("J", "objective"): {
        "label": "Optimization objective value",
        "ylim": (600.0, 1400.0),
        "yticks": [
            600.0,
            700.0,
            800.0,
            900.0,
            1000.0,
            1100.0,
            1200.0,
        ],
        "minor_step": 50.0,
        "filename": "jl_sensitivity_j_objective_bars",
        "value_format": "{:.1f}",
    },
    ("L", "objective"): {
        "label": "Optimization objective value",
        "ylim": (600.0, 1400.0),
        "yticks": [
            600.0,
            700.0,
            800.0,
            900.0,
            1000.0,
            1100.0,
            1200.0,
        ],
        "minor_step": 50.0,
        "filename": "jl_sensitivity_l_objective_bars",
        "value_format": "{:.1f}",
    },
    ("J", "outage"): {
        "label": "Peak continuous G2A outage time (s)",
        "ylim": (2.0, 8.0),
        "yticks": [2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
        "minor_step": 0.5,
        "filename": "jl_sensitivity_j_outage_bars",
        "value_format": "{:.2f}",
    },
    ("L", "outage"): {
        "label": "Peak continuous G2A outage time (s)",
        "ylim": (2.0, 13.0),
        "yticks": [float(value) for value in range(2, 13)],
        "minor_step": 0.5,
        "filename": "jl_sensitivity_l_outage_bars",
        "value_format": "{:.2f}",
    },
    ("J", "rate"): {
        "label": "Average uplink rate (MB/s)",
        "ylim": (2.50, 2.90),
        "yticks": [
            2.50,
            2.55,
            2.60,
            2.65,
            2.70,
            2.75,
            2.80,
            2.85,
            2.90,
        ],
        "minor_step": 0.025,
        "filename": "jl_sensitivity_j_rate_bars",
        "value_format": "{:.3f}",
    },
    ("L", "rate"): {
        "label": "Average uplink rate (MB/s)",
        "ylim": (2.60, 2.90),
        "yticks": [
            2.60,
            2.65,
            2.70,
            2.75,
            2.80,
            2.85,
            2.90,
        ],
        "minor_step": 0.025,
        "filename": "jl_sensitivity_l_rate_bars",
        "value_format": "{:.3f}",
    },
}

mpl.rcParams.update(
    {
        "font.family": ["Times New Roman", "Times", "DejaVu Serif"],
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.size": 6.5,
        "axes.labelsize": 6.8,
        "xtick.labelsize": 5.9,
        "ytick.labelsize": 5.9,
        "axes.linewidth": 0.65,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.major.width": 0.55,
        "ytick.major.width": 0.55,
        "axes.grid": False,
        "axes.spines.right": True,
        "axes.spines.top": True,
        "legend.frameon": True,
    }
)


def _place_value_labels(axis, candidates: list[dict], bar_boxes: list[dict]) -> None:
    if not candidates:
        return
    figure = axis.figure
    figure.canvas.draw()
    points_per_pixel = 72.0 / float(figure.dpi)
    pixels_per_point = 1.0 / points_per_pixel
    transform = axis.transData
    inverse = transform.inverted()
    obstacle_boxes = []
    half_bar_width = BAR_WIDTH * 0.88 / 2.0
    for box in bar_boxes:
        x_min_px = transform.transform(
            (float(box["x"]) - half_bar_width, float(box["y"]))
        )[0]
        x_max_px = transform.transform(
            (float(box["x"]) + half_bar_width, float(box["y"]))
        )[0]
        top_px = transform.transform(
            (float(box["x"]), float(box["y"]))
        )[1]
        obstacle_boxes.append(
            (
                float(x_min_px),
                float(x_max_px),
                float(top_px),
            )
        )
    prepared = []
    for candidate in candidates:
        x_px, y_px = transform.transform(
            (float(candidate["x"]), float(candidate["y"]))
        )
        text_width_pt = max(
            8.0,
            len(str(candidate["text"]))
            * VALUE_LABEL_FONT_PT
            * 0.60
            + 1.5,
        )
        half_width_px = (
            text_width_pt * pixels_per_point / 2.0
        )
        item = {
            **candidate,
            "x_px": float(x_px),
            "y_px": float(y_px),
            "x_min_px": float(x_px) - half_width_px,
            "x_max_px": float(x_px) + half_width_px,
        }
        prepared.append(item)

    prepared.sort(
        key=lambda item: (item["y_px"], item["x_px"]),
        reverse=True,
    )
    placed_boxes: list[tuple[float, float, float, float]] = []
    label_height_px = VALUE_LABEL_HEIGHT_PT * pixels_per_point
    label_gap_px = VALUE_LABEL_GAP_PT * pixels_per_point
    for item in prepared:
        bottom_px = item["y_px"] + (
            VALUE_LABEL_BASE_GAP_PT * pixels_per_point
        )
        overlapping_bar_tops = [
            top_px
            for x_min_px, x_max_px, top_px in obstacle_boxes
            if (
                item["x_min_px"] < x_max_px
                and item["x_max_px"] > x_min_px
            )
        ]
        if overlapping_bar_tops:
            bottom_px = max(
                bottom_px,
                max(overlapping_bar_tops)
                + VALUE_LABEL_BASE_GAP_PT * pixels_per_point,
            )
        while True:
            top_px = bottom_px + label_height_px
            collisions = [
                box
                for box in placed_boxes
                if (
                    item["x_min_px"] < box[1]
                    and item["x_max_px"] > box[0]
                    and bottom_px < box[3] + label_gap_px
                    and top_px > box[2] - label_gap_px
                )
            ]
            if not collisions:
                break
            bottom_px = max(box[3] for box in collisions) + (
                label_gap_px
            )
        top_px = bottom_px + label_height_px
        y_data = float(inverse.transform((0.0, bottom_px))[1])
        axis.annotate(
            item["text"],
            xy=(float(item["x"]), y_data),
            xytext=(0.0, 0.0),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=VALUE_LABEL_FONT_PT,
            color=LEVEL_COLORS[item["level"]],
            zorder=13,
        )
        placed_boxes.append(
            (
                item["x_min_px"],
                item["x_max_px"],
                bottom_px,
                top_px,
            )
        )


def _draw_panel(
    axis,
    rows: list[dict],
    *,
    sweep: str,
    metric: str,
) -> None:
    spec = BAR_METRICS[(sweep, metric)]
    x_key = "J" if sweep == "J" else "L"
    categories = tuple(J_VALUES if sweep == "J" else L_VALUES)
    positions = {
        value: float(index)
        for index, value in enumerate(categories)
    }
    span = spec["ylim"][1] - spec["ylim"][0]
    infeasible_y = spec["ylim"][0] + 0.04 * span
    label_candidates = []
    bar_boxes = []
    for level in LEVELS:
        offset = BAR_OFFSETS[level]
        bar_x = []
        bar_y = []
        for row in _sweep_rows(rows, sweep, level):
            x_value = positions[int(row[x_key])]
            value = _metric_value(row, metric)
            if not row["mission_complete"] or value is None:
                axis.plot(
                    x_value + offset,
                    infeasible_y,
                    marker="x",
                    markersize=5.1,
                    markeredgewidth=1.0,
                    color=INFEASIBLE_COLOR,
                    linestyle="none",
                    zorder=12,
                )
                continue
            bar_x.append(x_value + offset)
            bar_y.append(value)
            if not row["qos_feasible"]:
                axis.plot(
                    x_value + offset,
                    value,
                    marker="x",
                    markersize=4.9,
                    markeredgewidth=1.0,
                    color=VIOLATION_COLOR,
                    linestyle="none",
                    zorder=11,
                    clip_on=False,
                )
            else:
                label_candidates.append(
                    {
                        "group": int(row[x_key]),
                        "level": level,
                        "x": x_value + offset,
                        "y": value,
                        "text": spec["value_format"].format(value),
                    }
                )
        bar_boxes.extend(
            {"x": float(x_value), "y": float(y_value)}
            for x_value, y_value in zip(bar_x, bar_y)
        )
        axis.bar(
            np.asarray(bar_x, dtype=float),
            np.asarray(bar_y, dtype=float) - spec["ylim"][0],
            bottom=spec["ylim"][0],
            width=BAR_WIDTH * 0.88,
            color=LEVEL_COLORS[level],
            edgecolor="white",
            linewidth=0.35,
            zorder=3,
        )

    x_pad = 0.72 if sweep == "J" else 0.82
    axis.set_xlim(
        -x_pad,
        len(categories) - 1 + x_pad,
    )
    axis.set_xticks(
        [positions[value] for value in categories],
        [str(value) for value in categories],
    )
    axis.set_ylim(*spec["ylim"])
    axis.set_yticks(spec["yticks"])
    axis.yaxis.set_minor_locator(MultipleLocator(spec["minor_step"]))
    axis.tick_params(
        axis="y",
        which="minor",
        direction="in",
        length=1.8,
        width=0.4,
    )
    axis.set_xlabel(
        "Number of lookahead directions J"
        if sweep == "J"
        else "Samples per lookahead direction L",
        labelpad=2.0,
    )
    axis.set_ylabel(spec["label"], labelpad=2.4)
    axis.tick_params(length=2.8, pad=2.2)
    for spine in axis.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.65)
    _place_value_labels(axis, label_candidates, bar_boxes)


def _legend_handles(*, include_infeasible: bool) -> list:
    handles = [
        Patch(
            facecolor=LEVEL_COLORS[level],
            edgecolor="white",
            linewidth=0.35,
            label=LEVEL_LABELS[level],
        )
        for level in LEVELS
    ]
    handles.append(
        Line2D(
            [],
            [],
            linestyle="none",
            marker="x",
            markersize=4.9,
            markeredgewidth=1.0,
            color=VIOLATION_COLOR,
            label="QoS violation",
        )
    )
    if include_infeasible:
        handles.append(
            Line2D(
                [],
                [],
                linestyle="none",
                marker="x",
                markersize=5.1,
                markeredgewidth=1.0,
                color=INFEASIBLE_COLOR,
                label="Infeasible",
            )
        )
    return handles


def _include_infeasible(rows: list[dict], sweep: str) -> bool:
    return any(
        not row["mission_complete"]
        for level in LEVELS
        for row in _sweep_rows(rows, sweep, level)
    )


def _alignment_and_save(
    figure,
    stem: Path,
    *,
    axes,
    panel_ids,
    require_panel_labels: bool,
) -> None:
    sys.path.insert(0, str(SKILL_SCRIPTS))
    from audit_panel_alignment import require_matplotlib_panel_alignment

    QA_ROOT.mkdir(parents=True, exist_ok=True)
    qa_stem = QA_ROOT / stem.name
    require_matplotlib_panel_alignment(
        figure,
        axes=list(axes),
        panel_ids=list(panel_ids),
        json_out=qa_stem.with_suffix(".alignment.json"),
        overlay_svg=qa_stem.with_suffix(".alignment.svg"),
        require_panel_labels=require_panel_labels,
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


def plot_individual(
    rows: list[dict],
    sweep: str,
    metric: str,
) -> Path:
    figure, axis = plt.subplots(1, 1, figsize=(3.50, 2.78))
    figure.subplots_adjust(
        left=0.175,
        right=0.985,
        bottom=0.18,
        top=0.965,
    )
    _draw_panel(axis, rows, sweep=sweep, metric=metric)
    handles = _legend_handles(
        include_infeasible=_include_infeasible(rows, sweep)
    )
    by_label = {handle.get_label(): handle for handle in handles}
    handles = [
        by_label[LEVEL_LABELS["low"]],
        by_label[LEVEL_LABELS["high"]],
        *(
            [by_label["Infeasible"]]
            if "Infeasible" in by_label
            else []
        ),
        by_label[LEVEL_LABELS["medium"]],
        by_label["QoS violation"],
    ]
    legend_on_right = metric == "rate" or (
        metric == "outage" and sweep == "J"
    )
    legend_loc = "upper right" if legend_on_right else "upper left"
    legend_anchor = (
        (0.988, 0.988)
        if legend_on_right
        else (0.012, 0.988)
    )
    legend = axis.legend(
        handles=handles,
        loc=legend_loc,
        bbox_to_anchor=legend_anchor,
        borderaxespad=0.0,
        ncol=2,
        frameon=True,
        fancybox=False,
        framealpha=0.92,
        facecolor="white",
        edgecolor="#A6A6A6",
        handlelength=0.95,
        handletextpad=0.28,
        columnspacing=0.52,
        borderpad=0.16,
        labelspacing=0.14,
        fontsize=7.20,
    )
    legend.get_frame().set_linewidth(0.40)
    legend.set_zorder(20)
    stem = FIGURE_ROOT / BAR_METRICS[(sweep, metric)]["filename"]
    _alignment_and_save(
        figure,
        stem,
        axes=[axis],
        panel_ids=["a"],
        require_panel_labels=False,
    )
    return stem


def plot_combined(rows: list[dict]) -> Path:
    figure, axes_grid = plt.subplots(
        2,
        3,
        figsize=(7.48, 5.20),
    )
    figure.subplots_adjust(
        left=0.072,
        right=0.992,
        bottom=0.155,
        top=0.965,
        wspace=0.38,
        hspace=0.48,
    )
    panel_order = [
        ("J", "objective", "a"),
        ("J", "outage", "b"),
        ("J", "rate", "c"),
        ("L", "objective", "d"),
        ("L", "outage", "e"),
        ("L", "rate", "f"),
    ]
    for axis, (sweep, metric, panel) in zip(
        axes_grid.flat,
        panel_order,
    ):
        _draw_panel(axis, rows, sweep=sweep, metric=metric)
        axis.text(
            -0.17,
            1.07,
            panel,
            transform=axis.transAxes,
            fontsize=8.0,
            fontweight="bold",
            ha="left",
            va="top",
            color=INK,
            clip_on=False,
        )
    include_infeasible = any(
        not row["mission_complete"] for row in rows
    )
    legend = figure.legend(
        handles=_legend_handles(
            include_infeasible=include_infeasible
        ),
        loc="lower center",
        bbox_to_anchor=(0.53, 0.012),
        ncol=5,
        frameon=True,
        fancybox=False,
        framealpha=0.96,
        facecolor="white",
        edgecolor="#A6A6A6",
        handlelength=1.15,
        handletextpad=0.34,
        columnspacing=0.76,
        borderpad=0.26,
        labelspacing=0.22,
        fontsize=7.40,
    )
    legend.get_frame().set_linewidth(0.45)
    stem = FIGURE_ROOT / "jl_sensitivity_all_levels_bars_combined"
    _alignment_and_save(
        figure,
        stem,
        axes=list(axes_grid.flat),
        panel_ids=[item[2] for item in panel_order],
        require_panel_labels=True,
    )
    return stem


def main() -> None:
    FIGURE_ROOT.mkdir(parents=True, exist_ok=True)
    QA_ROOT.mkdir(parents=True, exist_ok=True)
    rows = load_rows()
    figures = {}
    for sweep in ("J", "L"):
        for metric in ("objective", "outage", "rate"):
            stem = plot_individual(rows, sweep, metric)
            figures[f"{sweep.lower()}_{metric}"] = str(
                stem.with_suffix(".pdf").resolve()
            )
    (OUTPUT_ROOT / "figure_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "plot_type": "grouped_bars",
                "levels": list(LEVELS),
                "figures": figures,
                "source_data": str(SOURCE_DATA.resolve()),
                "bar_width": BAR_WIDTH,
                "baseline_note": (
                    "Six separate grouped-bar figures. Each y-axis starts "
                    "at a rounded lower value just below the observed "
                    "minimum; objective panels use 600 s as the lower bound."
                ),
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    for path in figures.values():
        print(path)


if __name__ == "__main__":
    main()
