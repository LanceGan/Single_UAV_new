#!/usr/bin/env python3
"""Summarize and plot the current win1/win2 v12 eval-best results."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch
from mpl_toolkits.axes_grid1 import make_axes_locatable
import numpy as np

from plot_drm_guidance_gate_trajectories import (
    END_COLOR,
    INK,
    START_COLOR,
    _draw_landmarks,
    _draw_map,
    _load_maps,
    _style_map_axis,
)
from simulation_protocol import PROTOCOL


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "journal_results" / "e5-win1-win2-v12-trajectories-v1"
WIN1_COMMIT = "530993ab36fd5398f553abb711d4c3c4cf4ef86d"
WIN2_COMMIT = "7d2c6ba377d333a5c80a72010427ec457b58394e"

METHOD_STYLE = {
    "drm_ho": {
        "display": "DRM-HO",
        "branch": "origin/feat/win1",
        "commit": WIN1_COMMIT,
        "color": "#B33A3A",
    },
    "capud_g2a_tsp_ppo": {
        "display": "CAPUD-inspired PPO",
        "branch": "origin/feat/win1",
        "commit": WIN1_COMMIT,
        "color": "#2D6E91",
    },
    "sa_d3qn": {
        "display": "SA-D3QN",
        "branch": "origin/feat/win2",
        "commit": WIN2_COMMIT,
        "color": "#8A5A86",
    },
}

PLOT_RECORDS = (
    ("capud_g2a_tsp_ppo", "medium"),
    ("capud_g2a_tsp_ppo", "high"),
    ("sa_d3qn", "low"),
    ("sa_d3qn", "medium"),
    ("sa_d3qn", "high"),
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


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _eval_best(record: dict) -> dict:
    return record.get("eval_best") or record.get("best") or {}


def _load_record(method: str, level: str) -> dict:
    run_dir = OUTPUT / method / level
    metrics_path = run_dir / "metrics.json"
    if metrics_path.is_file():
        metrics = _read_json(metrics_path)
    else:
        history = _read_json(run_dir / "eval_history.json")
        metrics = dict(_eval_best(history))
    history = _read_json(run_dir / "eval_history.json")
    config = _read_json(run_dir / "run_config.json")
    best = _eval_best(history)
    evaluations = history.get("history", [])
    episodes = int(config.get("episodes", 0))
    last_episode = int(evaluations[-1].get("episode", 0))
    mission_complete = bool(metrics.get("mission_complete", False))
    task_time = float(metrics["task_time_s"])
    transmission_delay = float(metrics["transmission_delay_s"])
    return {
        "method_id": method,
        "method": METHOD_STYLE[method]["display"],
        "branch": METHOD_STYLE[method]["branch"],
        "commit": METHOD_STYLE[method]["commit"],
        "level": level,
        "eval_best_episode": int(best.get("episode", 0)),
        "training_last_episode": last_episode,
        "training_episodes": episodes,
        "training_complete": last_episode >= episodes,
        "evaluation_count": len(evaluations),
        "full_mission_evaluation_count": sum(
            bool(item.get("mission_complete", False)) for item in evaluations
        ),
        "qos_feasible_evaluation_count": sum(
            bool(item.get("qos_feasible", False)) for item in evaluations
        ),
        "maximum_visited_inspection_points": max(
            (int(item.get("visited_inspection_points", 0)) for item in evaluations),
            default=0,
        ),
        "mission_complete": mission_complete,
        "visited_inspection_points": int(
            metrics.get("visited_inspection_points", 0)
        ),
        "expected_inspection_points": int(
            metrics.get("expected_inspection_points", 8)
        ),
        "uploaded_mb": float(metrics.get("uploaded_mb", 0.0)),
        "expected_upload_mb": float(metrics.get("expected_upload_mb", 0.0)),
        "task_time_s": task_time,
        "transmission_delay_s": transmission_delay,
        "T_plus_tau_s": task_time + transmission_delay,
        "T_plus_tau_scope": (
            "complete_mission" if mission_complete else "partial_mission"
        ),
        "cmax_s": float(metrics.get("outage_time_s", 0.0)),
        "qos_budget_s": float(metrics.get("outage_limit_s", 5.0)),
        "qos_feasible": bool(metrics.get("qos_feasible", False)),
        "boundary_violations": int(metrics.get("boundary_violations", 0)),
        "stall_steps": int(metrics.get("stall_steps", 0)),
        "termination_reason": str(metrics.get("termination_reason", "")),
        "inspection_order": metrics.get("inspection_order")
        or config.get("order", []),
        "payloads_mb": metrics.get("payloads_mb")
        or config.get("payloads_mb", []),
        "source_run": str(run_dir),
    }


def _summary_records() -> list[dict]:
    records = [_load_record("drm_ho", "high")]
    records.extend(_load_record(method, level) for method, level in PLOT_RECORDS)
    return records


def _write_summary(records: list[dict]) -> None:
    payload = {
        "schema_version": 1,
        "protocol_version": PROTOCOL.version,
        "qos_budget_s": 5.0,
        "restriction": "DRM-HO High is summarized but intentionally not plotted.",
        "records": records,
    }
    (OUTPUT / "summary.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    fieldnames = [
        "method",
        "level",
        "branch",
        "commit",
        "eval_best_episode",
        "training_last_episode",
        "training_episodes",
        "training_complete",
        "evaluation_count",
        "full_mission_evaluation_count",
        "qos_feasible_evaluation_count",
        "maximum_visited_inspection_points",
        "mission_complete",
        "visited_inspection_points",
        "expected_inspection_points",
        "uploaded_mb",
        "expected_upload_mb",
        "task_time_s",
        "transmission_delay_s",
        "T_plus_tau_s",
        "T_plus_tau_scope",
        "cmax_s",
        "qos_budget_s",
        "qos_feasible",
        "boundary_violations",
        "stall_steps",
        "termination_reason",
        "inspection_order",
    ]
    with (OUTPUT / "summary.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for item in records:
            row = {key: item[key] for key in fieldnames}
            row["inspection_order"] = " -> ".join(
                str(value) for value in item["inspection_order"]
            )
            writer.writerow(row)


def _draw_trajectory(axis, positions: np.ndarray, color: str) -> None:
    positions = np.asarray(positions, dtype=float) * 100.0
    axis.plot(
        positions[:, 0],
        positions[:, 1],
        color="white",
        linewidth=3.2,
        alpha=0.90,
        zorder=5,
    )
    axis.plot(
        positions[:, 0],
        positions[:, 1],
        color=color,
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
                color=color,
                zorder=7,
            )
        )


def _save_with_qa(figure, stem: Path, axis, colorbar_axis) -> None:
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


def _plot_record(record: dict, maps: dict) -> None:
    run_dir = Path(record["source_run"])
    trace_path = run_dir / "trajectory.npz"
    if not trace_path.is_file():
        raise FileNotFoundError(trace_path)
    with np.load(trace_path, allow_pickle=False) as payload:
        positions = np.asarray(payload["positions"], dtype=float)

    style = METHOD_STYLE[record["method_id"]]
    level_title = record["level"].capitalize()
    figure, axis = plt.subplots(figsize=(89 / 25.4, 112 / 25.4))
    figure.subplots_adjust(left=0.15, right=0.93, bottom=0.10, top=0.70)
    mesh = _draw_map(axis, maps["g2a"])
    _draw_trajectory(axis, positions, style["color"])
    _draw_landmarks(axis)
    _style_map_axis(axis, show_xlabel=True, show_ylabel=True)

    completion_text = (
        "complete" if record["mission_complete"] else "mission incomplete"
    )
    figure.text(
        0.15,
        0.985,
        f"{record['method']} · {level_title} load · G2A downlink\n"
        f"{record['visited_inspection_points']}/{record['expected_inspection_points']} points · "
        f"{record['uploaded_mb']:.1f}/{record['expected_upload_mb']:.0f} MB\n"
        f"T+τ={record['T_plus_tau_s']:.1f} s · "
        f"Cmax={record['cmax_s']:.1f} s "
        f"(limit {record['qos_budget_s']:.1f} s) · {completion_text}",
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
            color=style["color"],
            linewidth=1.45,
            label=f"{record['method']} eval-best trajectory",
        ),
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="None",
            markerfacecolor="#F7F7F7",
            markeredgecolor=INK,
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
            label="Target endpoint",
        ),
    ]
    legend = figure.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.15, 0.84),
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

    figure_dir = OUTPUT / "figures"
    figure_dir.mkdir(parents=True, exist_ok=True)
    stem = figure_dir / f"{record['method_id']}_{record['level']}_eval_best_trajectory"
    _save_with_qa(figure, stem, axis, colorbar_axis)


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    records = _summary_records()
    _write_summary(records)
    maps = _load_maps(Path(PROTOCOL.map_directory))
    for record in records:
        if record["method_id"] == "drm_ho" and record["level"] == "high":
            continue
        _plot_record(record, maps)
    print(
        json.dumps(
            {
                "output": str(OUTPUT),
                "summary_json": str(OUTPUT / "summary.json"),
                "summary_csv": str(OUTPUT / "summary.csv"),
                "figures": [
                    f"{method}_{level}"
                    for method, level in PLOT_RECORDS
                ],
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
