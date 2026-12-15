#!/usr/bin/env python3
"""Render straight-line inspection-order previews from frozen E5 orders."""

from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as path_effects
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch

from simulation_protocol import PROTOCOL


ROOT = Path(__file__).resolve().parent
DEFAULT_ORDERS = (
    ROOT
    / "journal_results"
    / "e5-official-v10-heading-cones"
    / "orders.json"
)
DEFAULT_OUTPUT = (
    ROOT
    / "journal_results"
    / "e5-official-v10-heading-cones"
    / "order_previews"
)
LEVEL_ORDER = ("low", "medium", "high")
LEVEL_LABEL = {"low": "Low", "medium": "Medium", "high": "High"}
PIPELINES = (
    ("drm_ho", "DRM-HO"),
    ("distance_tsp_ca_td3", "Distance-TSP + CA-TD3"),
    ("mco_astar_eeap_pso", "MCO-A* + EEAP-PSO"),
    ("eega_td3", "EEGA + TD3"),
    ("capud_g2a_tsp_ppo", "CAPUD"),
    ("sa_d3qn", "SA-D3QN"),
)
LEVEL_COLOR = {
    "low": "#2B6CB0",
    "medium": "#D97706",
    "high": "#23845B",
}
DUPLICATE_COLOR = "#7251A3"
IDENTICAL_COLOR = "#374151"
INK = "#252525"
GRID = "#D9DDE3"
START_COLOR = "#0072B2"
END_COLOR = "#C2413B"
NODE_FILL = "#F7F7F7"


plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
        "font.size": 7.0,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": 0.7,
        "xtick.labelsize": 6.2,
        "ytick.labelsize": 6.2,
    }
)


@dataclass(frozen=True)
class Route:
    pipeline_id: str
    pipeline_label: str
    level: str
    order: tuple[int, ...]
    points: tuple[tuple[float, float], ...]
    straight_line_length_m: float

    @property
    def sequence_text(self) -> str:
        return " → ".join(str(node) for node in self.order)


def _order_groups(orders: dict, pipeline_id: str):
    grouped: dict[tuple[int, ...], list[str]] = {}
    for level in LEVEL_ORDER:
        order = tuple(int(node) for node in orders[pipeline_id][level]["order"])
        grouped.setdefault(order, []).append(level)
    return grouped


def _make_routes(orders: dict) -> list[Route]:
    start = tuple(map(float, PROTOCOL.start_xy_m))
    end = tuple(map(float, PROTOCOL.end_xy_m))
    nodes = {
        index: tuple(map(float, point))
        for index, point in enumerate(PROTOCOL.inspection_xy_m, start=1)
    }
    routes = []
    for pipeline_id, pipeline_label in PIPELINES:
        for level in LEVEL_ORDER:
            order = tuple(
                int(node) for node in orders[pipeline_id][level]["order"]
            )
            points = (start, *(nodes[node] for node in order), end)
            length = sum(
                math.dist(left, right)
                for left, right in zip(points, points[1:])
            )
            routes.append(
                Route(
                    pipeline_id=pipeline_id,
                    pipeline_label=pipeline_label,
                    level=level,
                    order=order,
                    points=points,
                    straight_line_length_m=length,
                )
            )
    return routes


def _draw_arrow(axis, start, end, color):
    delta = (end[0] - start[0], end[1] - start[1])
    if math.hypot(*delta) < 1e-9:
        return
    patch = FancyArrowPatch(
        start,
        end,
        arrowstyle="-|>",
        mutation_scale=7.0,
        linewidth=0.85,
        color=color,
        shrinkA=5.5,
        shrinkB=5.5,
        zorder=4,
    )
    axis.add_patch(patch)


def _draw_static_features(axis, *, annotate_ends=True):
    start = PROTOCOL.start_xy_m
    end = PROTOCOL.end_xy_m
    nodes = PROTOCOL.inspection_xy_m
    axis.scatter(
        [start[0]],
        [start[1]],
        marker="s",
        s=34,
        color=START_COLOR,
        edgecolor="white",
        linewidth=0.7,
        zorder=8,
        label="Start",
    )
    axis.scatter(
        [end[0]],
        [end[1]],
        marker="*",
        s=58,
        color=END_COLOR,
        edgecolor="white",
        linewidth=0.55,
        zorder=8,
        label="End",
    )
    for number, point in enumerate(nodes, start=1):
        axis.scatter(
            [point[0]],
            [point[1]],
            s=34,
            facecolor=NODE_FILL,
            edgecolor=INK,
            linewidth=0.65,
            zorder=7,
        )
        label = axis.annotate(
            str(number),
            point,
            xytext=(4.5, 4.0),
            textcoords="offset points",
            fontsize=5.5,
            color=INK,
            fontweight="bold",
            zorder=9,
        )
        label.set_path_effects(
            [path_effects.withStroke(linewidth=1.5, foreground="white")]
        )
    if annotate_ends:
        axis.annotate(
            "Start",
            start,
            xytext=(6, -10),
            textcoords="offset points",
            fontsize=5.5,
            color=START_COLOR,
            fontweight="bold",
        )
        axis.annotate(
            "End",
            end,
            xytext=(-12, -10),
            textcoords="offset points",
            fontsize=5.5,
            color=END_COLOR,
            fontweight="bold",
            ha="right",
        )


def _style_axis(axis, *, show_xlabel=True, show_ylabel=True):
    axis.set_xlim(0, 2000)
    axis.set_ylim(0, 2000)
    axis.set_aspect("equal", adjustable="box")
    axis.set_xticks((0, 500, 1000, 1500, 2000))
    axis.set_yticks((0, 500, 1000, 1500, 2000))
    axis.grid(color=GRID, linewidth=0.45, alpha=0.75, zorder=0)
    axis.set_axisbelow(True)
    axis.tick_params(width=0.55, length=2.2, pad=1.8)
    if show_xlabel:
        axis.set_xlabel("X (m)", labelpad=2.0)
    else:
        axis.tick_params(labelbottom=False)
    if show_ylabel:
        axis.set_ylabel("Y (m)", labelpad=2.0)
    else:
        axis.tick_params(labelleft=False)


def _draw_pipeline(
    axis,
    pipeline_id,
    routes,
    *,
    compact=False,
    panel_letter=None,
    annotate_ends=True,
    show_xlabel=True,
    show_ylabel=True,
):
    _style_axis(
        axis,
        show_xlabel=show_xlabel,
        show_ylabel=show_ylabel,
    )
    _draw_static_features(axis, annotate_ends=annotate_ends)
    pipeline_label = next(
        label for pid, label in PIPELINES if pid == pipeline_id
    )
    grouped = {}
    for route in routes:
        grouped.setdefault(route.order, []).append(route.level)

    handles = []
    if len(grouped) == 1:
        order, levels = next(iter(grouped.items()))
        route = next(route for route in routes if route.order == order)
        color = IDENTICAL_COLOR
        if compact:
            label = "All" if len(levels) == 3 else "+".join(
                {"low": "L", "medium": "M", "high": "H"}[level]
                for level in levels
            )
        else:
            label = "All loads" if len(levels) == 3 else " + ".join(
                LEVEL_LABEL[level] for level in levels
            )
        x, y = zip(*route.points)
        axis.plot(x, y, color="white", linewidth=3.0, alpha=0.82, zorder=3)
        axis.plot(x, y, color=color, linewidth=1.35, zorder=5)
        for left, right in zip(route.points, route.points[1:]):
            _draw_arrow(axis, left, right, color)
        handles.append(
            Line2D(
                [0],
                [0],
                color=color,
                linewidth=1.35,
                label=(
                    label
                    if compact
                    else f"{label}: {route.sequence_text}"
                ),
            )
        )
    else:
        for order, levels in grouped.items():
            route = next(route for route in routes if route.order == order)
            color = (
                DUPLICATE_COLOR
                if compact and len(levels) > 1
                else LEVEL_COLOR[levels[0]]
            )
            if compact:
                label = "+".join(
                    {"low": "L", "medium": "M", "high": "H"}[level]
                    for level in levels
                )
            else:
                label = " + ".join(
                    LEVEL_LABEL[level] for level in levels
                )
            x, y = zip(*route.points)
            axis.plot(x, y, color="white", linewidth=2.8, alpha=0.72, zorder=3)
            axis.plot(x, y, color=color, linewidth=1.25, zorder=5)
            for left, right in zip(route.points, route.points[1:]):
                _draw_arrow(axis, left, right, color)
            handles.append(
                Line2D(
                    [0],
                    [0],
                    color=color,
                    linewidth=1.25,
                    label=(
                        label
                        if compact
                        else f"{label}: {route.sequence_text}"
                    ),
                )
            )
    title = pipeline_label
    axis.set_title(
        title,
        loc="left",
        x=0.055 if panel_letter else 0.0,
        fontsize=7.2,
        pad=4.0,
        fontweight="normal",
    )
    if panel_letter:
        axis.text(
            -0.015,
            1.025,
            panel_letter,
            transform=axis.transAxes,
            ha="left",
            va="bottom",
            fontsize=7.2,
            fontweight="bold",
            color=INK,
        )
    return handles


def _save(figure, stem: Path):
    try:
        from audit_panel_alignment import require_matplotlib_panel_alignment
    except ImportError as exc:
        raise RuntimeError(
            "nature-figure panel alignment helper is unavailable"
        ) from exc
    figure.canvas.draw()
    require_matplotlib_panel_alignment(
        figure,
        json_out=stem.with_suffix(".alignment.json"),
        overlay_svg=stem.with_suffix(".alignment.svg"),
        tolerance_pt=1.5,
        gutter_tolerance_pt=1.5,
        require_panel_labels=True,
        strict=True,
    )
    figure.savefig(stem.with_suffix(".pdf"), bbox_inches=None)
    figure.savefig(stem.with_suffix(".svg"), bbox_inches=None)
    figure.savefig(stem.with_suffix(".png"), dpi=600, bbox_inches=None)
    figure.savefig(stem.with_suffix(".tiff"), dpi=600, bbox_inches=None)
    plt.close(figure)


def _write_overview(routes, output: Path):
    figure, axes = plt.subplots(
        2,
        3,
        figsize=(183 / 25.4, 128 / 25.4),
        sharex=True,
        sharey=True,
    )
    figure.subplots_adjust(
        left=0.055,
        right=0.995,
        bottom=0.105,
        top=0.955,
        wspace=0.10,
        hspace=0.18,
    )
    for index, (axis, (pipeline_id, _label)) in enumerate(
        zip(axes.flat, PIPELINES)
    ):
        pipeline_routes = [
            route for route in routes if route.pipeline_id == pipeline_id
        ]
        handles = _draw_pipeline(
            axis,
            pipeline_id,
            pipeline_routes,
            compact=True,
            panel_letter=chr(ord("a") + index),
            annotate_ends=False,
            show_xlabel=index >= 3,
            show_ylabel=index % 3 == 0,
        )
    shared_handles = [
        Line2D([0], [0], color=LEVEL_COLOR["low"], linewidth=1.3, label="Low"),
        Line2D(
            [0],
            [0],
            color=LEVEL_COLOR["medium"],
            linewidth=1.3,
            label="Medium",
        ),
        Line2D(
            [0],
            [0],
            color=LEVEL_COLOR["high"],
            linewidth=1.3,
            label="High",
        ),
        Line2D(
            [0],
            [0],
            color=DUPLICATE_COLOR,
            linewidth=1.3,
            label="Shared order",
        ),
        Line2D(
            [0],
            [0],
            color=IDENTICAL_COLOR,
            linewidth=1.3,
            label="All levels",
        ),
        Line2D(
            [0],
            [0],
            marker="s",
            linestyle="None",
            color=START_COLOR,
            markerfacecolor=START_COLOR,
            markeredgecolor="white",
            markersize=5.0,
            label="Start",
        ),
        Line2D(
            [0],
            [0],
            marker="*",
            linestyle="None",
            color=END_COLOR,
            markerfacecolor=END_COLOR,
            markeredgecolor="white",
            markersize=7.0,
            label="End",
        ),
    ]
    figure.legend(
        handles=shared_handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.012),
        ncol=7,
        fontsize=6.0,
        frameon=False,
        handlelength=1.7,
        columnspacing=1.2,
        handletextpad=0.45,
    )
    _save(figure, output / "order_straight_line_overview")


def _write_individual(routes, output: Path):
    for pipeline_id, pipeline_label in PIPELINES:
        pipeline_routes = [
            route for route in routes if route.pipeline_id == pipeline_id
        ]
        figure, axis = plt.subplots(
            figsize=(103 / 25.4, 103 / 25.4)
        )
        figure.subplots_adjust(
            left=0.12,
            right=0.985,
            bottom=0.38,
            top=0.93,
        )
        handles = _draw_pipeline(
            axis,
            pipeline_id,
            pipeline_routes,
            annotate_ends=False,
        )
        handles = [
            *handles,
            Line2D(
                [0],
                [0],
                marker="s",
                linestyle="None",
                color=START_COLOR,
                markerfacecolor=START_COLOR,
                markeredgecolor="white",
                markersize=5.0,
                label="Start",
            ),
            Line2D(
                [0],
                [0],
                marker="*",
                linestyle="None",
                color=END_COLOR,
                markerfacecolor=END_COLOR,
                markeredgecolor="white",
                markersize=7.0,
                label="End",
            ),
        ]
        axis.legend(
            handles=handles,
            loc="upper center",
            bbox_to_anchor=(0.5, -0.10),
            ncol=1,
            fontsize=6.0,
            frameon=True,
            fancybox=False,
            framealpha=0.92,
            facecolor="white",
            edgecolor="#B8BCC4",
            borderpad=0.5,
            labelspacing=0.35,
            handlelength=1.8,
        )
        _save(figure, output / f"order_straight_line_{pipeline_id}")


def _write_manifest(routes, output: Path, orders_path: Path):
    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
    ).strip()
    payload = {
        "schema": "v10-straight-line-order-preview-v1",
        "source_commit": commit,
        "orders_path": str(orders_path.resolve()),
        "protocol_version": PROTOCOL.version,
        "legend": "Straight segments connect start, ordered inspection points, and end; no learned trajectory is implied.",
        "routes": [
            {
                "pipeline_id": route.pipeline_id,
                "pipeline": route.pipeline_label,
                "level": route.level,
                "order": list(route.order),
                "sequence": route.sequence_text,
                "straight_line_length_m": route.straight_line_length_m,
            }
            for route in routes
        ],
    }
    (output / "order_straight_line_manifest.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    with (output / "order_straight_line_routes.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=(
                "pipeline_id",
                "pipeline",
                "level",
                "order",
                "sequence",
                "straight_line_length_m",
            ),
            lineterminator="\n",
        )
        writer.writeheader()
        for route in routes:
            writer.writerow(
                {
                    "pipeline_id": route.pipeline_id,
                    "pipeline": route.pipeline_label,
                    "level": route.level,
                    "order": " ".join(map(str, route.order)),
                    "sequence": route.sequence_text,
                    "straight_line_length_m": (
                        f"{route.straight_line_length_m:.3f}"
                    ),
                }
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--orders", type=Path, default=DEFAULT_ORDERS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    orders_payload = json.loads(args.orders.read_text(encoding="utf-8"))
    orders = orders_payload["orders"]
    routes = _make_routes(orders)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    _write_manifest(routes, output, args.orders)
    _write_overview(routes, output)
    _write_individual(routes, output)
    print(json.dumps({"output": str(output), "routes": len(routes)}, indent=2))


if __name__ == "__main__":
    main()
