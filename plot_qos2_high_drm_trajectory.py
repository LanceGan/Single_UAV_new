#!/usr/bin/env python3
"""Plot the Q=2 s High-load DRM-HO eval-best trajectory."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from mpl_toolkits.axes_grid1 import make_axes_locatable
import numpy as np

from evaluate_policy import evaluate_checkpoint, load_run_context
from plot_drm_guidance_gate_trajectories import (
    END_COLOR,
    START_COLOR,
    TRAJECTORY_COLOR,
    _draw_landmarks,
    _draw_map,
    _draw_trajectory,
    _load_maps,
    _style_map_axis,
)
from simulation_protocol import PROTOCOL


ROOT = Path(__file__).resolve().parent
DEFAULT_RUN_DIR = (
    ROOT
    / "journal_results"
    / "e5-v23-drm-qos-strict-boost-300ep-v1-stopped-20261206"
    / "qos2"
    / "baseline"
    / "high"
    / "td3_bc"
)
DEFAULT_OUTPUT = (
    ROOT / "journal_results" / "e5-v24-q2-high-drm-trajectory-v1"
)

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": [
            "Arial",
            "Helvetica",
            "Liberation Sans",
            "DejaVu Sans",
        ],
        "font.size": 7.0,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "axes.spines.right": False,
        "axes.spines.top": False,
        "axes.linewidth": 0.8,
    }
)


def _save_with_qa(figure, stem, axis, colorbar_axis):
    from audit_panel_alignment import require_matplotlib_panel_alignment

    figure.canvas.draw()
    require_matplotlib_panel_alignment(
        figure,
        json_out=stem.with_suffix(".alignment.json"),
        overlay_svg=stem.with_suffix(".alignment.svg"),
        tolerance_pt=1.5,
        gutter_tolerance_pt=1.5,
        require_panel_labels=False,
        axes=[axis],
        exclude_axes=[colorbar_axis],
        strict=True,
    )
    figure.savefig(stem.with_suffix(".pdf"), bbox_inches=None)
    figure.savefig(stem.with_suffix(".svg"), bbox_inches=None)
    figure.savefig(stem.with_suffix(".png"), dpi=600, bbox_inches=None)
    figure.savefig(stem.with_suffix(".tiff"), dpi=600, bbox_inches=None)
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    run_dir = args.run_dir.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = run_dir / "models" / "td3_bc_td3_actoreval_best.pth"
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)

    context = load_run_context(
        run_dir,
        bandwidth_mhz=PROTOCOL.bandwidth_mhz,
    )
    with contextlib.redirect_stdout(io.StringIO()):
        report, trace = evaluate_checkpoint(context, checkpoint)
    eval_payload = json.loads(
        (run_dir / "eval_history.json").read_text(encoding="utf-8")
    )
    best = eval_payload.get("eval_best") or {}
    (output / "metrics.json").write_text(
        json.dumps(
            {
                "source_run": str(run_dir),
                "checkpoint": str(checkpoint),
                "eval_best_episode": best.get("episode"),
                "expected": {
                    key: best.get(key)
                    for key in (
                        "task_time_s",
                        "transmission_delay_s",
                        "outage_time_s",
                        "uploaded_mb",
                        "visited_inspection_points",
                    )
                },
                "reevaluation": report,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    np.savez_compressed(output / "trajectory.npz", **trace)

    maps = _load_maps(Path(PROTOCOL.map_directory))
    figure, axis = plt.subplots(figsize=(89 / 25.4, 108 / 25.4))
    figure.subplots_adjust(left=0.15, right=0.93, bottom=0.10, top=0.72)
    mesh = _draw_map(axis, maps["g2a"])
    _draw_trajectory(axis, trace)
    _draw_landmarks(axis)
    _style_map_axis(axis, show_xlabel=True, show_ylabel=True)
    objective = float(report["task_time_s"]) + float(
        report["transmission_delay_s"]
    )
    figure.text(
        0.15,
        0.985,
        "High load · Q=2 s · G2A downlink\n"
        f"{report['visited_inspection_points']}/8, "
        f"{report['uploaded_mb']:.0f} MB | "
        f"T+τ={objective:.1f} s | Cmax={report['outage_time_s']:.1f} s",
        ha="left",
        va="top",
        fontsize=7.0,
    )
    divider = make_axes_locatable(axis)
    colorbar_axis = divider.append_axes("right", size="5%", pad=0.07)
    colorbar = figure.colorbar(mesh, cax=colorbar_axis)
    colorbar.ax.set_title(
        "Coverage\nprobability",
        fontsize=5.8,
        pad=3.0,
    )
    colorbar.ax.tick_params(labelsize=5.7, length=2.0, width=0.55)
    colorbar.outline.set_linewidth(0.55)
    handles = [
        Line2D(
            [0],
            [0],
            color=TRAJECTORY_COLOR,
            linewidth=1.45,
            label="DRM-HO eval-best trajectory",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="None",
            markerfacecolor="#F7F7F7",
            markeredgecolor="#202020",
            markeredgewidth=0.65,
            markersize=4.8,
            label="Inspection point",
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
    legend = figure.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.15, 0.86),
        bbox_transform=figure.transFigure,
        frameon=True,
        framealpha=0.92,
        facecolor="white",
        edgecolor="#555555",
        fontsize=5.8,
        handlelength=1.8,
        borderpad=0.45,
        labelspacing=0.35,
    )
    for text in legend.get_texts():
        text.set_fontfamily("Times New Roman")
    stem = output / "qos2_high_drm_ho_trajectory"
    _save_with_qa(figure, stem, axis, colorbar_axis)
    print(
        json.dumps(
            {
                "output": str(output),
                "pdf": str(stem.with_suffix(".pdf")),
                "metrics": report,
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
