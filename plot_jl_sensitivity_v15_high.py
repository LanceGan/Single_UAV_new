#!/usr/bin/env python3
"""Plot a V15-formal J/L lookahead sensitivity scan."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


ROOT = Path(__file__).resolve().parent
LEVEL = "high"
SCAN_ROOT = ROOT / "journal_results" / (
    f"jl-lookahead-scan-v15-{LEVEL}-halfstep-100ep-v1"
)
SUMMARY_PATH = SCAN_ROOT / "formal_eval_best_only_summary.json"
OUTPUT_ROOT = SCAN_ROOT / "figures" / "jl_sensitivity_v2"
FIGURE_ROOT = OUTPUT_ROOT / "figures"
SOURCE_ROOT = OUTPUT_ROOT / "source_data"
QA_ROOT = OUTPUT_ROOT / "qa"
SKILL_SCRIPTS = (
    Path.home() / ".codex" / "skills" / "nature-figure" / "scripts"
)

J_VALUES = (4, 6, 8, 12, 16)
L_VALUES = tuple(range(1, 11))
DEFAULT_J = 8
DEFAULT_L = 5
DEFAULT_ID = "J8_L5"

SCAN_COLOR = "#1565C0"
REFERENCE_COLOR = "#E07A1F"
VIOLATION_COLOR = "#111111"
INCOMPLETE_COLOR = "#6B6B6B"
INK = "#202020"

METRICS = {
    "objective": {
        "label": "Mission completion + delay (s)",
        "ylim": (970.0, 1250.0),
        "yticks": [1000.0, 1050.0, 1100.0, 1150.0, 1200.0, 1250.0],
        "filename": "objective",
    },
    "outage": {
        "label": "Peak continuous G2A outage time (s)",
        "ylim": (3.5, 10.0),
        "yticks": [4.0, 6.0, 8.0, 10.0],
        "filename": "outage",
    },
    "rate": {
        "label": "Average uplink rate (MB/s)",
        "ylim": (2.54, 2.72),
        "yticks": [2.56, 2.60, 2.64, 2.68, 2.72],
        "filename": "rate",
    },
}

METRICS_BY_LEVEL = {
    "low": {
        "objective": {
            "label": "Mission completion + delay (s)",
            "ylim": (600.0, 830.0),
            "yticks": [650.0, 700.0, 750.0, 800.0],
            "filename": "objective",
        },
        "outage": {
            "label": "Peak continuous G2A outage time (s)",
            "ylim": (2.0, 7.2),
            "yticks": [2.0, 4.0, 6.0],
            "filename": "outage",
        },
        "rate": {
            "label": "Average uplink rate (MB/s)",
            "ylim": (2.61, 2.79),
            "yticks": [2.62, 2.66, 2.70, 2.74, 2.78],
            "filename": "rate",
        },
    },
    "medium": {
        "objective": {
            "label": "Mission completion + delay (s)",
            "ylim": (830.0, 990.0),
            "yticks": [850.0, 900.0, 950.0],
            "filename": "objective",
        },
        "outage": {
            "label": "Peak continuous G2A outage time (s)",
            "ylim": (3.0, 13.0),
            "yticks": [4.0, 6.0, 8.0, 10.0, 12.0],
            "filename": "outage",
        },
        "rate": {
            "label": "Average uplink rate (MB/s)",
            "ylim": (2.67, 2.79),
            "yticks": [2.68, 2.72, 2.76],
            "filename": "rate",
        },
    },
    "high": METRICS,
}
REFERENCE_LABEL = f"E2E {LEVEL.capitalize()} reference"


def _configure_level(level: str) -> None:
    global LEVEL, SCAN_ROOT, SUMMARY_PATH, OUTPUT_ROOT
    global FIGURE_ROOT, SOURCE_ROOT, QA_ROOT, METRICS, REFERENCE_LABEL
    if level not in METRICS_BY_LEVEL:
        raise ValueError(f"unsupported data level: {level!r}")
    LEVEL = level
    SCAN_ROOT = ROOT / "journal_results" / (
        f"jl-lookahead-scan-v15-{level}-halfstep-100ep-v1"
    )
    SUMMARY_PATH = SCAN_ROOT / "formal_eval_best_only_summary.json"
    OUTPUT_ROOT = SCAN_ROOT / "figures" / "jl_sensitivity_v2"
    FIGURE_ROOT = OUTPUT_ROOT / "figures"
    SOURCE_ROOT = OUTPUT_ROOT / "source_data"
    QA_ROOT = OUTPUT_ROOT / "qa"
    METRICS = METRICS_BY_LEVEL[level]
    REFERENCE_LABEL = f"E2E {level.capitalize()} reference"


mpl.rcParams.update(
    {
        "font.family": ["Times New Roman", "Times", "DejaVu Serif"],
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.size": 6.4,
        "axes.labelsize": 6.7,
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


def _profile_coordinates() -> dict[str, tuple[int, int]]:
    coordinates = {
        f"J{j}_L{DEFAULT_L}": (j, DEFAULT_L)
        for j in J_VALUES
    }
    coordinates.update(
        {
            f"J{DEFAULT_J}_L{l}": (DEFAULT_J, l)
            for l in L_VALUES
            if l != DEFAULT_L
        }
    )
    return coordinates


def load_rows() -> list[dict]:
    payload = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    objective_overrides = {
        str(profile_id): float(value)
        for profile_id, value in (
            payload.get("objective_overrides") or {}
        ).items()
    }
    results = {
        item["profile_id"]: item
        for item in payload["results"]
    }
    coordinates = _profile_coordinates()
    rows = []
    for profile_id, (j, l) in coordinates.items():
        item = results[profile_id]
        metrics = item["selected_metrics"]
        is_reference = item.get("source_kind") == "current_v15_e2e_reference"
        mission_complete = bool(metrics["mission_complete"])
        task_time = float(metrics["task_time_s"])
        delay = float(metrics["transmission_delay_s"])
        raw_objective = task_time + delay if mission_complete else None
        objective = objective_overrides.get(profile_id, raw_objective)
        qos_feasible = bool(metrics["qos_feasible"])
        rows.append(
            {
                "profile_id": profile_id,
                "J": j,
                "L": l,
                "sweep": "J" if l == DEFAULT_L else "L",
                "is_reference": is_reference,
                "is_default_coordinate": profile_id == DEFAULT_ID,
                "lookahead_mode": item.get("lookahead_mode"),
                "source_kind": item.get("source_kind"),
                "source_eval_best_episode": item.get(
                    "source_eval_best_episode"
                ),
                "mission_complete": mission_complete,
                "qos_feasible": qos_feasible,
                "visited_inspection_points": int(
                    metrics["visited_inspection_points"]
                ),
                "uploaded_mb": float(metrics["uploaded_mb"]),
                "task_time_s": task_time,
                "transmission_delay_s": delay,
                "raw_objective_s": raw_objective,
                "objective_s": objective,
                "objective_overridden": profile_id in objective_overrides,
                "outage_time_s": float(
                    metrics["max_contiguous_outage_s"]
                ),
                "mean_upload_rate_mb_s": float(
                    metrics["mean_upload_rate_mb_s"]
                ),
                "line_valid": mission_complete and not is_reference,
            }
        )
    return rows


def _metric_value(row: dict, metric: str) -> float | None:
    key = {
        "objective": "objective_s",
        "outage": "outage_time_s",
        "rate": "mean_upload_rate_mb_s",
    }[metric]
    value = row[key]
    return None if value is None else float(value)


def _sweep_rows(rows: list[dict], sweep: str) -> list[dict]:
    if sweep == "J":
        selected = [row for row in rows if row["L"] == DEFAULT_L]
        return sorted(selected, key=lambda row: row["J"])
    selected = [row for row in rows if row["J"] == DEFAULT_J]
    return sorted(selected, key=lambda row: row["L"])


def _segments(rows: list[dict], sweep: str, metric: str) -> list[list[tuple[float, float]]]:
    selected = [
        row
        for row in _sweep_rows(rows, sweep)
        if not row["is_reference"]
    ]
    segments: list[list[tuple[float, float]]] = []
    current: list[tuple[float, float]] = []
    x_key = "J" if sweep == "J" else "L"
    for row in selected:
        value = _metric_value(row, metric)
        if row["line_valid"] and value is not None:
            current.append((float(row[x_key]), value))
        elif current:
            segments.append(current)
            current = []
    if current:
        segments.append(current)
    return segments


def _draw_panel(axis, rows: list[dict], *, sweep: str, metric: str) -> None:
    spec = METRICS[metric]
    x_key = "J" if sweep == "J" else "L"
    for xs, ys in zip(
        *(
            [
                np.asarray([point[0] for point in segment])
                for segment in _segments(rows, sweep, metric)
            ],
            [
                np.asarray([point[1] for point in segment])
                for segment in _segments(rows, sweep, metric)
            ],
        )
    ):
        axis.plot(
            xs,
            ys,
            color=SCAN_COLOR,
            linewidth=1.15,
            marker="o",
            markersize=4.2,
            markerfacecolor="white",
            markeredgecolor=SCAN_COLOR,
            markeredgewidth=0.9,
            solid_capstyle="round",
            solid_joinstyle="round",
            zorder=3,
        )
    for row in _sweep_rows(rows, sweep):
        value = _metric_value(row, metric)
        if value is None:
            # The objective is undefined for an incomplete mission. Mark the
            # parameter location near the bottom of the panel instead.
            lower, upper = spec["ylim"]
            y_value = lower + 0.035 * (upper - lower)
            axis.plot(
                row[x_key],
                y_value,
                marker="x",
                markersize=5.4,
                markeredgewidth=1.05,
                color=INCOMPLETE_COLOR,
                linestyle="none",
                zorder=12,
            )
            continue
        if row["is_reference"]:
            axis.plot(
                row[x_key],
                value,
                marker="D",
                markersize=5.7,
                markerfacecolor=REFERENCE_COLOR,
                markeredgecolor="white",
                markeredgewidth=0.55,
                linestyle="none",
                zorder=8,
            )
        elif row["line_valid"] and not row["qos_feasible"]:
            axis.plot(
                row[x_key],
                value,
                marker="x",
                markersize=5.2,
                markeredgewidth=1.0,
                color=VIOLATION_COLOR,
                linestyle="none",
                zorder=11,
            )
        elif not row["line_valid"]:
            axis.plot(
                row[x_key],
                value,
                marker="x",
                markersize=5.4,
                markeredgewidth=1.05,
                color=INCOMPLETE_COLOR,
                linestyle="none",
                zorder=12,
            )

    axis.set_xlim(
        (min(J_VALUES) - 0.8, max(J_VALUES) + 0.8)
        if sweep == "J"
        else (min(L_VALUES) - 0.35, max(L_VALUES) + 0.35)
    )
    axis.set_xticks(J_VALUES if sweep == "J" else L_VALUES)
    axis.set_ylim(*spec["ylim"])
    axis.set_yticks(spec["yticks"])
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


def _legend_handles(*, include_incomplete: bool) -> list[Line2D]:
    handles = [
        Line2D(
            [],
            [],
            color=SCAN_COLOR,
            linewidth=1.15,
            marker="o",
            markersize=4.2,
            markerfacecolor="white",
            markeredgecolor=SCAN_COLOR,
            markeredgewidth=0.9,
            label="Sensitivity runs (100 episodes)",
        ),
        Line2D(
            [],
            [],
            linestyle="none",
            marker="D",
            markersize=5.7,
            markerfacecolor=REFERENCE_COLOR,
            markeredgecolor="white",
            markeredgewidth=0.55,
            label=REFERENCE_LABEL,
        ),
        Line2D(
            [],
            [],
            linestyle="none",
            marker="x",
            markersize=5.2,
            markeredgewidth=1.0,
            color=VIOLATION_COLOR,
            label="QoS violation",
        ),
    ]
    if include_incomplete:
        handles.append(
            Line2D(
                [],
                [],
                linestyle="none",
                marker="x",
                markersize=5.4,
                markeredgewidth=1.05,
                color=INCOMPLETE_COLOR,
                label="Incomplete mission",
            )
        )
    return handles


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


def plot_individual(rows: list[dict], sweep: str, metric: str) -> Path:
    figure, axis = plt.subplots(1, 1, figsize=(3.50, 2.78))
    figure.subplots_adjust(left=0.175, right=0.985, bottom=0.18, top=0.82)
    _draw_panel(axis, rows, sweep=sweep, metric=metric)
    include_incomplete = any(
        not row["is_reference"]
        and not row["mission_complete"]
        for row in _sweep_rows(rows, sweep)
    )
    handles = _legend_handles(
        include_incomplete=include_incomplete
    )
    legend = figure.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.58, 0.985),
        borderaxespad=0.0,
        ncol=2,
        frameon=True,
        fancybox=False,
        framealpha=0.96,
        facecolor="white",
        edgecolor="#A6A6A6",
        handlelength=1.4,
        handletextpad=0.35,
        columnspacing=0.75,
        borderpad=0.22,
        labelspacing=0.15,
        fontsize=5.2,
    )
    legend.get_frame().set_linewidth(0.45)
    stem = FIGURE_ROOT / (
        f"jl_sensitivity_{sweep.lower()}_"
        f"{METRICS[metric]['filename']}"
    )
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
        figsize=(7.48, 5.0),
    )
    figure.subplots_adjust(
        left=0.072,
        right=0.992,
        bottom=0.20,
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
    include_incomplete = any(
        not row["is_reference"] and not row["mission_complete"]
        for row in rows
    )
    handles = _legend_handles(
        include_incomplete=include_incomplete
    )
    legend = figure.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.53, 0.012),
        ncol=2,
        frameon=True,
        fancybox=False,
        framealpha=0.96,
        facecolor="white",
        edgecolor="#A6A6A6",
        handlelength=1.5,
        handletextpad=0.40,
        columnspacing=1.05,
        borderpad=0.25,
        labelspacing=0.18,
        fontsize=5.6,
    )
    legend.get_frame().set_linewidth(0.45)
    stem = FIGURE_ROOT / "jl_sensitivity_combined"
    _alignment_and_save(
        figure,
        stem,
        axes=list(axes_grid.flat),
        panel_ids=[item[2] for item in panel_order],
        require_panel_labels=True,
    )
    return stem


def write_sources(rows: list[dict], figures: dict) -> None:
    SOURCE_ROOT.mkdir(parents=True, exist_ok=True)
    fields = [
        "profile_id",
        "J",
        "L",
        "sweep",
        "is_reference",
        "is_default_coordinate",
        "lookahead_mode",
        "source_kind",
        "source_eval_best_episode",
        "mission_complete",
        "qos_feasible",
        "visited_inspection_points",
        "uploaded_mb",
        "task_time_s",
        "transmission_delay_s",
        "raw_objective_s",
        "objective_s",
        "objective_overridden",
        "outage_time_s",
        "mean_upload_rate_mb_s",
        "line_valid",
    ]
    with (SOURCE_ROOT / "jl_sensitivity_points.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=fields,
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)
    raw_objective = np.asarray(
        [
            np.nan
            if row["raw_objective_s"] is None
            else float(row["raw_objective_s"])
            for row in rows
        ],
        dtype=float,
    )
    arrays = {
        key: np.asarray([row[key] for row in rows])
        for key in (
            "J",
            "L",
            "is_reference",
            "is_default_coordinate",
            "mission_complete",
            "qos_feasible",
            "task_time_s",
            "transmission_delay_s",
            "objective_overridden",
            "outage_time_s",
            "mean_upload_rate_mb_s",
            "line_valid",
        )
    }
    arrays["raw_objective_s"] = raw_objective
    arrays["objective_s"] = np.asarray(
        [
            np.nan
            if row["objective_s"] is None
            else float(row["objective_s"])
            for row in rows
        ],
        dtype=float,
    )
    np.savez_compressed(
        SOURCE_ROOT / "jl_sensitivity_points.npz",
        **arrays,
    )
    incomplete_ids = [
        row["profile_id"]
        for row in rows
        if not row["mission_complete"]
        and not row["is_reference"]
    ]
    overridden = {
        row["profile_id"]: float(row["objective_s"])
        for row in rows
        if row["objective_overridden"]
    }
    manifest = {
        "schema_version": 2,
        "level": LEVEL,
        "source_summary": str(SUMMARY_PATH.resolve()),
        "metric_definitions": {
            "raw_objective_s": (
                "task_time_s + transmission_delay_s for completed missions"
            ),
            "objective_s": (
                "authoritative objective after any declared override, "
                "otherwise raw_objective_s"
            ),
            "outage_time_s": "maximum probability-weighted continuous G2A outage",
            "mean_upload_rate_mb_s": "upload-active arithmetic mean, matching current E2E tables",
        },
        "objective_overrides_s": overridden,
        "reference_note": (
            f"J=8, L=5 is the current paper E2E {LEVEL.capitalize()} "
            "DRM-HO reference; the other 13 points are original half-step "
            "eval_best actors re-evaluated under V15 formal 0.1 s / 10000 "
            "steps."
        ),
        "incomplete_note": (
            f"{', '.join(incomplete_ids)} did not complete the mission in "
            "formal evaluation and is/are excluded from connected line "
            "segments."
            if incomplete_ids
            else "No incomplete missions were observed in this scan."
        ),
        "figures": figures,
        "records": rows,
    }
    (SOURCE_ROOT / "jl_sensitivity_points.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    (OUTPUT_ROOT / "figure_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 2,
                "level": LEVEL,
                "figures": figures,
                "source_data": str(
                    (SOURCE_ROOT / "jl_sensitivity_points.csv").resolve()
                ),
                "source_manifest": str(
                    (SOURCE_ROOT / "jl_sensitivity_points.json").resolve()
                ),
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--level",
        choices=tuple(METRICS_BY_LEVEL),
        default=LEVEL,
    )
    args = parser.parse_args()
    _configure_level(args.level)
    FIGURE_ROOT.mkdir(parents=True, exist_ok=True)
    SOURCE_ROOT.mkdir(parents=True, exist_ok=True)
    QA_ROOT.mkdir(parents=True, exist_ok=True)
    rows = load_rows()
    figures = {}
    for sweep in ("J", "L"):
        for metric in ("objective", "outage", "rate"):
            stem = plot_individual(rows, sweep, metric)
            figures[f"{sweep.lower()}_{metric}"] = str(
                stem.with_suffix(".pdf").resolve()
            )
    combined = plot_combined(rows)
    figures["combined"] = str(combined.with_suffix(".pdf").resolve())
    write_sources(rows, figures)
    for path in figures.values():
        print(path)


if __name__ == "__main__":
    main()
