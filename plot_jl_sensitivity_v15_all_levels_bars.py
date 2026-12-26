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

BAR_WIDTH = 0.27
BAR_OFFSETS = {
    "low": -BAR_WIDTH,
    "medium": 0.0,
    "high": BAR_WIDTH,
}
VIOLATION_COLOR = "#D32F2F"

BAR_METRICS = {
    ("J", "objective"): {
        "label": "Optimization objective value",
        "ylim": (600.0, 1300.0),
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
        "ylim": (600.0, 1300.0),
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
        "ylim": (2.0, 7.5),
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
        "ylim": (2.50, 2.85),
        "yticks": [2.50, 2.55, 2.60, 2.65, 2.70, 2.75, 2.80, 2.85],
        "minor_step": 0.025,
        "filename": "jl_sensitivity_j_rate_bars",
        "value_format": "{:.3f}",
    },
    ("L", "rate"): {
        "label": "Average uplink rate (MB/s)",
        "ylim": (2.60, 2.85),
        "yticks": [2.60, 2.65, 2.70, 2.75, 2.80, 2.85],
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
                axis.text(
                    x_value + offset,
                    value + 0.015 * span,
                    spec["value_format"].format(value),
                    rotation=90,
                    rotation_mode="anchor",
                    ha="left",
                    va="center",
                    fontsize=5.2,
                    color=INK,
                    zorder=13,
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

    axis.set_xlim(
        -0.58,
        len(categories) - 1 + 0.58,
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
        top=0.78,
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
    legend = figure.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.58, 0.992),
        borderaxespad=0.0,
        ncol=2,
        frameon=True,
        fancybox=False,
        framealpha=0.96,
        facecolor="white",
        edgecolor="#A6A6A6",
        handlelength=1.25,
        handletextpad=0.35,
        columnspacing=0.72,
        borderpad=0.22,
        labelspacing=0.20,
        fontsize=7.40,
    )
    legend.get_frame().set_linewidth(0.45)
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
