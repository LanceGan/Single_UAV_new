#!/usr/bin/env python3
"""Plot formal E1 Lookahead-On/Off performance comparison bars."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


ROOT = Path(__file__).resolve().parent
OUTPUT_ROOT = (
    ROOT / "journal_results" / "lookahead-ablation-performance-bars-v1"
)
SOURCE_CSV = (
    OUTPUT_ROOT
    / "source_data"
    / "e1_lookahead_performance_points.csv"
)
SKILL_SCRIPTS = (
    Path.home() / ".codex" / "skills" / "nature-figure" / "scripts"
)

LEVELS = ("low", "medium", "high")
MODES = ("on", "off")
FIGURE_SIZE_IN = (4.55, 3.35)
BAR_WIDTH = 0.32
BAR_OFFSET = 0.18
X_LIMITS = (-0.55, 2.55)
COLORS = {
    "on": "#0072B2",
    "off": "#D55E00",
}
LABELS = {
    "on": "Lookahead-On",
    "off": "Lookahead-Off",
}


@dataclass(frozen=True)
class MetricSpec:
    key: str
    field: str
    filename: str
    ylabel: str
    ylim: tuple[float, float]
    yticks: tuple[float, ...]
    value_format: str
    label_pad: float


METRICS = (
    MetricSpec(
        key="objective",
        field="optimization_objective_s",
        filename="e1_lookahead_performance_objective",
        ylabel="Optimization objective value (s)",
        ylim=(600.0, 1100.0),
        yticks=(600.0, 700.0, 800.0, 900.0, 1000.0, 1100.0),
        value_format="{:.1f}",
        label_pad=12.0,
    ),
    MetricSpec(
        key="outage",
        field="peak_continuous_outage_s",
        filename="e1_lookahead_performance_outage",
        ylabel="Peak continuous G2A outage time (s)",
        ylim=(2.0, 5.2),
        yticks=(2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0),
        value_format="{:.2f}",
        label_pad=0.06,
    ),
    MetricSpec(
        key="rate",
        field="average_uplink_rate_mb_s",
        filename="e1_lookahead_performance_rate",
        ylabel="Average uplink rate (MB/s)",
        ylim=(2.58, 2.82),
        yticks=(2.60, 2.65, 2.70, 2.75, 2.80),
        value_format="{:.3f}",
        label_pad=0.006,
    ),
)

mpl.rcParams.update(
    {
        "font.family": [
            "Times New Roman",
            "Times",
            "STIXGeneral",
            "DejaVu Serif",
        ],
        "font.sans-serif": [
            "Arial",
            "Helvetica",
            "DejaVu Sans",
        ],
        "font.size": 9.5,
        "axes.labelsize": 10.5,
        "xtick.labelsize": 9.0,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.0,
        "axes.linewidth": 0.75,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.unicode_minus": True,
        "savefig.facecolor": "white",
    }
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_points(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    observed = {(row["level"], row["mode"]) for row in rows}
    expected = {
        (level, mode)
        for level in LEVELS
        for mode in MODES
    }
    if observed != expected or len(rows) != len(expected):
        raise ValueError(
            f"point matrix drifted: observed={observed}, expected={expected}"
        )
    parsed = []
    for row in rows:
        point = {
            "level": row["level"],
            "mode": row["mode"],
            "eval_best_episode": int(row["eval_best_episode"]),
            "source": row["source"],
        }
        for field in (
            "task_time_s",
            "transmission_delay_s",
            "optimization_objective_s",
            "peak_continuous_outage_s",
            "average_uplink_rate_mb_s",
        ):
            point[field] = float(row[field])
        objective = (
            point["task_time_s"] + point["transmission_delay_s"]
        )
        if abs(objective - point["optimization_objective_s"]) > 0.06:
            raise ValueError(
                f"{row['level']}/{row['mode']} objective mismatch: "
                f"{point['optimization_objective_s']} != {objective}"
            )
        parsed.append(point)
    return parsed


def _legend_handles() -> list[Line2D]:
    return [
        Line2D(
            [],
            [],
            marker="s",
            linestyle="none",
            markersize=7.0,
            markerfacecolor=COLORS[mode],
            markeredgecolor="white",
            markeredgewidth=0.7,
            label=LABELS[mode],
        )
        for mode in MODES
    ]


def _save(
    figure,
    axis,
    *,
    spec: MetricSpec,
    output_root: Path,
) -> dict[str, str]:
    sys.path.insert(0, str(SKILL_SCRIPTS))
    from audit_panel_alignment import require_matplotlib_panel_alignment

    figures_dir = output_root / "figures"
    qa_dir = output_root / "qa"
    figures_dir.mkdir(parents=True, exist_ok=True)
    qa_dir.mkdir(parents=True, exist_ok=True)
    stem = figures_dir / spec.filename
    figure.canvas.draw()
    require_matplotlib_panel_alignment(
        figure,
        axes=[axis],
        panel_ids=["a"],
        json_out=qa_dir / f"{stem.name}.alignment.json",
        overlay_svg=qa_dir / f"{stem.name}.alignment.svg",
        require_panel_labels=False,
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
    return {
        suffix: str(stem.with_suffix(suffix).resolve())
        for suffix in (".pdf", ".svg", ".png", ".tiff")
    }


def plot_metric(
    points: list[dict],
    spec: MetricSpec,
    *,
    output_root: Path,
) -> dict[str, str]:
    by_key = {
        (point["level"], point["mode"]): point
        for point in points
    }
    figure, axis = plt.subplots(1, 1, figsize=FIGURE_SIZE_IN)
    figure.subplots_adjust(
        left=0.18,
        right=0.97,
        bottom=0.16,
        top=0.84,
    )
    x = np.arange(len(LEVELS), dtype=float)
    offsets = {"on": -BAR_OFFSET, "off": BAR_OFFSET}
    baseline = spec.ylim[0]
    for mode in MODES:
        values = np.asarray(
            [
                by_key[(level, mode)][spec.field]
                for level in LEVELS
            ],
            dtype=float,
        )
        bars = axis.bar(
            x + offsets[mode],
            values - baseline,
            bottom=baseline,
            width=BAR_WIDTH,
            color=COLORS[mode],
            edgecolor="white",
            linewidth=0.8,
            zorder=3,
        )
        for bar, value in zip(bars, values):
            axis.text(
                bar.get_x() + bar.get_width() / 2.0,
                float(value) + spec.label_pad,
                spec.value_format.format(float(value)),
                ha="center",
                va="bottom",
                fontsize=7.4,
                color="#202020",
                zorder=5,
            )
    axis.set_xlim(*X_LIMITS)
    axis.set_ylim(*spec.ylim)
    axis.set_yticks(spec.yticks)
    axis.set_xticks(x)
    axis.set_xticklabels([level.capitalize() for level in LEVELS])
    axis.set_ylabel(spec.ylabel, labelpad=5)
    axis.grid(False)
    axis.tick_params(
        direction="in",
        length=3,
        width=0.7,
        top=True,
        right=True,
        pad=6,
    )
    for spine in axis.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.75)
    legend = figure.legend(
        handles=_legend_handles(),
        loc="upper center",
        bbox_to_anchor=(0.56, 0.995),
        ncol=2,
        frameon=True,
        facecolor="white",
        framealpha=0.96,
        edgecolor="#BDBDBD",
        fancybox=False,
        borderpad=0.28,
        handlelength=1.25,
        handletextpad=0.35,
        columnspacing=1.0,
        borderaxespad=0.0,
    )
    legend.get_frame().set_linewidth(0.55)
    legend.set_zorder(20)
    return _save(
        figure,
        axis,
        spec=spec,
        output_root=output_root,
    )


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=SOURCE_CSV)
    parser.add_argument("--output", type=Path, default=OUTPUT_ROOT)
    args = parser.parse_args(argv)
    source = args.source.resolve()
    output_root = args.output.resolve()
    points = load_points(source)
    figures = {
        spec.key: plot_metric(
            points,
            spec,
            output_root=output_root,
        )
        for spec in METRICS
    }
    manifest = {
        "schema_version": 1,
        "experiment": "formal E1 lookahead ablation performance comparison",
        "source_csv": str(source),
        "source_csv_sha256": sha256_file(source),
        "levels": list(LEVELS),
        "modes": list(MODES),
        "mode_labels": LABELS,
        "metrics": {
            spec.key: {
                "field": spec.field,
                "ylabel": spec.ylabel,
                "ylim": list(spec.ylim),
                "yticks": list(spec.yticks),
                "value_format": spec.value_format,
            }
            for spec in METRICS
        },
        "plot_style": {
            "figure_size_in": list(FIGURE_SIZE_IN),
            "bar_width": BAR_WIDTH,
            "bar_offset": BAR_OFFSET,
            "background_grid": False,
            "legend_position": "inside canvas above axes",
            "value_labels_horizontal": True,
        },
        "points": points,
        "figures": figures,
    }
    (output_root / "figure_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
