#!/usr/bin/env python3
"""Plot DRM-HO v11 short-gate eval-best trajectories on both radio maps."""

from __future__ import annotations

import argparse
import contextlib
import csv
import io
import json
import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as path_effects
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch

from evaluate_policy import evaluate_checkpoint, load_run_context
from simulation_protocol import PROTOCOL


ROOT = Path(__file__).resolve().parent
DEFAULT_RUN_ROOT = (
    ROOT
    / "journal_results"
    / "e5-drm-guidance-gate-v1"
    / "learning"
    / "drm_ho"
    / "baseline"
)
DEFAULT_MAP_DIR = ROOT / "results" / "radio_maps_v6_b10_dense"
DEFAULT_OUTPUT = (
    ROOT
    / "journal_results"
    / "e5-drm-guidance-gate-v1"
    / "figures"
)
LEVELS = ("low", "medium", "high")
LEVEL_LABEL = {"low": "Low", "medium": "Medium", "high": "High"}
TRAJECTORY_COLOR = "#D43D51"
START_COLOR = "#0072B2"
END_COLOR = "#F28E2B"
INK = "#202020"

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
        "font.size": 7.0,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": 0.8,
    }
)


def _evaluate_levels(run_root: Path):
    records = {}
    for level in LEVELS:
        run_dir = run_root / level / "td3_bc"
        checkpoint = run_dir / "models" / "td3_bc_td3_actoreval_best.pth"
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        context = load_run_context(run_dir)
        with contextlib.redirect_stdout(io.StringIO()):
            report, trace = evaluate_checkpoint(context, checkpoint)
        eval_payload = json.loads(
            (run_dir / "eval_history.json").read_text(encoding="utf-8")
        )
        best = eval_payload.get("eval_best") or eval_payload.get("best") or {}
        records[level] = {
            "run_dir": run_dir,
            "checkpoint": checkpoint,
            "report": report,
            "trace": trace,
            "eval_best_episode": best.get("episode"),
        }
    return records


def _load_maps(map_dir: Path):
    with np.load(map_dir / "RadioMap_A2G.npz", allow_pickle=False) as payload:
        a2g = {
            "x": np.asarray(payload["x_m"], dtype=float),
            "y": np.asarray(payload["y_m"], dtype=float),
            "values": np.asarray(payload["mean_snr_db"], dtype=float),
            "label": "Mean A2G SNR (dB)",
            "title": "A2G uplink",
            "vmin": 10.0,
            "vmax": 34.0,
        }
    with np.load(map_dir / "RadioMap_G2A.npz", allow_pickle=False) as payload:
        g2a = {
            "x": np.asarray(payload["x_m"], dtype=float),
            "y": np.asarray(payload["y_m"], dtype=float),
            "values": np.asarray(payload["coverage_probability"], dtype=float),
            "label": "G2A coverage probability",
            "title": "G2A downlink",
            "vmin": 0.0,
            "vmax": 1.0,
        }
    return {"a2g": a2g, "g2a": g2a}


def _panel_label(axis, label):
    artist = axis.text(
        -0.015,
        1.025,
        label,
        transform=axis.transAxes,
        ha="left",
        va="bottom",
        fontsize=7.5,
        fontweight="bold",
        color=INK,
    )
    artist.set_path_effects(
        [path_effects.withStroke(linewidth=1.8, foreground="white")]
    )


def _style_map_axis(axis, *, show_xlabel: bool, show_ylabel: bool):
    axis.set_xlim(0, 2000)
    axis.set_ylim(0, 2000)
    axis.set_xticks((0, 500, 1000, 1500, 2000))
    axis.set_yticks((0, 500, 1000, 1500, 2000))
    axis.set_aspect("equal", adjustable="box")
    axis.tick_params(
        width=0.65,
        length=2.8,
        pad=2.0,
        labelsize=6.0,
        labelbottom=show_xlabel,
        labelleft=show_ylabel,
    )
    axis.set_xlabel("X (m)" if show_xlabel else "", labelpad=2.0)
    axis.set_ylabel("Y (m)" if show_ylabel else "", labelpad=2.0)


def _draw_map(axis, map_data):
    mesh = axis.contourf(
        map_data["x"],
        map_data["y"],
        map_data["values"],
        levels=32,
        cmap="viridis",
        vmin=map_data["vmin"],
        vmax=map_data["vmax"],
        antialiased=False,
    )
    mesh.set_edgecolor("none")
    return mesh


def _draw_trajectory(axis, trace):
    positions = np.asarray(trace["positions"], dtype=float) * 100.0
    axis.plot(
        positions[:, 0],
        positions[:, 1],
        color="white",
        linewidth=3.2,
        alpha=0.88,
        zorder=5,
    )
    axis.plot(
        positions[:, 0],
        positions[:, 1],
        color=TRAJECTORY_COLOR,
        linewidth=1.45,
        zorder=6,
    )
    stride = max(600, len(positions) // 8)
    for index in range(stride // 2, len(positions) - 1, stride):
        start = positions[index]
        end = positions[min(index + stride // 3, len(positions) - 1)]
        if np.linalg.norm(end - start) < 10.0:
            continue
        axis.add_patch(
            FancyArrowPatch(
                start,
                end,
                arrowstyle="-|>",
                mutation_scale=7.0,
                linewidth=0.7,
                color=TRAJECTORY_COLOR,
                zorder=7,
            )
        )


def _draw_landmarks(axis):
    nodes = np.asarray(PROTOCOL.inspection_xy_m, dtype=float)
    axis.scatter(
        nodes[:, 0],
        nodes[:, 1],
        s=28,
        marker="o",
        facecolor="#F7F7F7",
        edgecolor=INK,
        linewidth=0.65,
        zorder=8,
    )
    for number, point in enumerate(nodes, start=1):
        text = axis.annotate(
            str(number),
            point,
            xytext=(3.0, 3.8),
            textcoords="offset points",
            fontsize=5.2,
            color="white",
            fontweight="bold",
            zorder=9,
        )
        text.set_path_effects(
            [path_effects.withStroke(linewidth=1.6, foreground=INK)]
        )
    start = PROTOCOL.start_xy_m
    end = PROTOCOL.end_xy_m
    axis.scatter(
        [start[0]],
        [start[1]],
        s=36,
        marker="s",
        color=START_COLOR,
        edgecolor="white",
        linewidth=0.7,
        zorder=10,
    )
    axis.scatter(
        [end[0]],
        [end[1]],
        s=58,
        marker="*",
        color=END_COLOR,
        edgecolor="white",
        linewidth=0.6,
        zorder=10,
    )


def _metrics(report):
    objective = float(report["task_time_s"]) + float(
        report["transmission_delay_s"]
    )
    return (
        f"{report['visited_inspection_points']}/8, "
        f"{report['uploaded_mb']:.0f} MB  |  "
        f"T+τ={objective:.1f} s  |  Cmax={report['outage_time_s']:.1f} s"
    )


def _add_legends(figure, handles):
    figure.legend(
        handles=handles,
        loc="lower center",
        ncol=3,
        frameon=False,
        fontsize=6.2,
        handlelength=2.0,
        columnspacing=1.8,
        bbox_to_anchor=(0.5, 0.004),
    )


def _save(figure, stem: Path, *, panel_labels, axes=None):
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
        require_panel_labels=panel_labels,
        axes=axes,
        exclude_axes=[
            axis
            for axis in figure.axes
            if str(axis.get_label()).startswith("<colorbar")
        ],
        strict=True,
    )
    for suffix in (".pdf", ".svg"):
        figure.savefig(stem.with_suffix(suffix), bbox_inches=None)
    figure.savefig(stem.with_suffix(".png"), dpi=600, bbox_inches=None)
    figure.savefig(stem.with_suffix(".tiff"), dpi=600, bbox_inches=None)
    plt.close(figure)


def _plot_overview(records, maps, output: Path):
    figure, axes = plt.subplots(
        3,
        2,
        figsize=(183 / 25.4, 188 / 25.4),
    )
    figure.subplots_adjust(
        left=0.06,
        right=0.985,
        bottom=0.17,
        top=0.955,
        wspace=0.08,
        hspace=0.20,
    )
    meshes = {}
    for row, level in enumerate(LEVELS):
        record = records[level]
        report = record["report"]
        for column, kind in enumerate(("a2g", "g2a")):
            axis = axes[row, column]
            meshes[kind] = _draw_map(axis, maps[kind])
            _draw_trajectory(axis, record["trace"])
            _draw_landmarks(axis)
            _style_map_axis(
                axis,
                show_xlabel=row == 2,
                show_ylabel=column == 0,
            )
            axis.set_title(
                f"{LEVEL_LABEL[level]} · {maps[kind]['title']}\n"
                f"{_metrics(report)}",
                loc="left",
                x=0.065,
                fontsize=6.4,
                pad=3.0,
            )
            _panel_label(axis, chr(ord("a") + row * 2 + column))

    colorbar_axes = (
        figure.add_axes((0.14, 0.058, 0.28, 0.012)),
        figure.add_axes((0.61, 0.058, 0.28, 0.012)),
    )
    for kind, colorbar_axis in zip(("a2g", "g2a"), colorbar_axes):
        colorbar = figure.colorbar(
            meshes[kind],
            cax=colorbar_axis,
            orientation="horizontal",
            ticks=(
                (10, 15, 20, 25, 30)
                if kind == "a2g"
                else (0.0, 0.25, 0.5, 0.75, 1.0)
            ),
        )
        colorbar.ax.set_title(
            maps[kind]["label"],
            fontsize=6.2,
            pad=2.0,
        )
        colorbar.ax.tick_params(labelsize=5.7, length=2.0, width=0.55)
        colorbar.outline.set_linewidth(0.55)

    handles = [
        Line2D(
            [0],
            [0],
            color=TRAJECTORY_COLOR,
            linewidth=1.4,
            label="DRM-HO eval-best trajectory",
        ),
        Line2D(
            [0],
            [0],
            marker="s",
            linestyle="None",
            color=START_COLOR,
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
            markeredgecolor="white",
            markersize=7.0,
            label="End",
        ),
    ]
    _add_legends(figure, handles)
    _save(
        figure,
        output / "drm_ho_v11_eval_best_trajectories_overview",
        panel_labels=True,
    )


def _plot_individual(records, maps, output: Path):
    handles = [
        Line2D(
            [0],
            [0],
            color=TRAJECTORY_COLOR,
            linewidth=1.4,
            label="DRM-HO eval-best trajectory",
        ),
        Line2D(
            [0],
            [0],
            marker="s",
            linestyle="None",
            color=START_COLOR,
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
            markeredgecolor="white",
            markersize=7.0,
            label="End",
        ),
    ]
    for level in LEVELS:
        record = records[level]
        for kind in ("a2g", "g2a"):
            figure, axis = plt.subplots(figsize=(103 / 25.4, 112 / 25.4))
            figure.subplots_adjust(
                left=0.15,
                right=0.965,
                bottom=0.28,
                top=0.89,
            )
            mesh = _draw_map(axis, maps[kind])
            _draw_trajectory(axis, record["trace"])
            _draw_landmarks(axis)
            _style_map_axis(axis, show_xlabel=True, show_ylabel=True)
            axis.set_title(
                f"{LEVEL_LABEL[level]} · {maps[kind]['title']}\n"
                f"{_metrics(record['report'])}",
                loc="left",
                x=0.02,
                fontsize=7.1,
                pad=5.0,
            )
            colorbar_axis = figure.add_axes((0.22, 0.10, 0.62, 0.018))
            colorbar = figure.colorbar(
                mesh,
                cax=colorbar_axis,
                orientation="horizontal",
            )
            colorbar.ax.set_title(
                maps[kind]["label"],
                fontsize=6.2,
                pad=2.0,
            )
            colorbar.ax.tick_params(labelsize=5.8, length=2.0, width=0.55)
            colorbar.outline.set_linewidth(0.55)
            figure.legend(
                handles=handles,
                loc="lower center",
                bbox_to_anchor=(0.5, 0.015),
                ncol=3,
                frameon=False,
                fontsize=5.9,
                handlelength=1.8,
                columnspacing=1.1,
            )
            _save(
                figure,
                output / f"drm_ho_v11_{level}_{kind}_trajectory",
                panel_labels=False,
                axes=[axis],
            )


def _write_records(records, output: Path):
    payload = {
        "schema": "drm-ho-v11-eval-best-trajectory-v1",
        "protocol_version": PROTOCOL.version,
        "levels": [],
    }
    rows = []
    for level in LEVELS:
        record = records[level]
        report = record["report"]
        rows.append(
            {
                "level": level,
                "episode": record["eval_best_episode"],
                "visited_inspection_points": report[
                    "visited_inspection_points"
                ],
                "uploaded_mb": report["uploaded_mb"],
                "task_time_s": report["task_time_s"],
                "transmission_delay_s": report["transmission_delay_s"],
                "objective_s": (
                    float(report["task_time_s"])
                    + float(report["transmission_delay_s"])
                ),
                "max_contiguous_outage_s": report["outage_time_s"],
                "qos_feasible": report["qos_feasible"],
                "inspection_order": " ".join(
                    map(str, report["inspection_order"])
                ),
                "checkpoint": str(record["checkpoint"]),
            }
        )
        payload["levels"].append(rows[-1])
        np.savez_compressed(
            output / f"drm_ho_v11_{level}_trajectory.npz",
            positions_m=np.asarray(record["trace"]["positions"]) * 100.0,
            time_s=np.asarray(record["trace"]["time_s"]),
            visited_points=np.asarray(record["trace"]["visited_points"]),
            g2a_outage_probability=np.asarray(
                record["trace"]["g2a_outage_probability"]
            ),
            a2g_snr_db=np.asarray(record["trace"]["a2g_snr_db"]),
            current_contiguous_outage_s=np.asarray(
                record["trace"]["current_contiguous_outage_s"]
            ),
        )
    (output / "drm_ho_v11_trajectory_metrics.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    with (output / "drm_ho_v11_trajectory_metrics.csv").open(
        "w", encoding="utf-8", newline=""
    ) as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=rows[0].keys(),
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=DEFAULT_RUN_ROOT)
    parser.add_argument("--map-dir", type=Path, default=DEFAULT_MAP_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    records = _evaluate_levels(args.run_root.resolve())
    maps = _load_maps(args.map_dir.resolve())
    _write_records(records, output)
    _plot_overview(records, maps, output)
    _plot_individual(records, maps, output)
    print(json.dumps({"output": str(output), "levels": len(records)}, indent=2))


if __name__ == "__main__":
    main()
