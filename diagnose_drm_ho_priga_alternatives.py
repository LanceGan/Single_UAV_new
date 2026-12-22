#!/usr/bin/env python3
"""Replay DRM-HO eval-best actors on each level's second-best PRIGA order."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
import numpy as np

from evaluation_protocol import CONTIGUOUS_OUTAGE_MODE
from run_weighted_contiguous_outage_replay import ReplayJob, _replay_one
from simulation_protocol import PROTOCOL


ROOT = Path(__file__).resolve().parent
V13_ROOT = ROOT / "journal_results" / "e5-final-v13-all-results-v1"
OUTPUT_ROOT = (
    ROOT / "journal_results" / "diagnostics"
    / "drm-ho-priga-second-best-weighted-v2"
)
LEVELS = ("low", "medium")
BEST_ORDER = (1, 8, 6, 5, 3, 2, 7, 4)
SECOND_BEST_ORDER = {
    "low": (1, 8, 6, 5, 4, 7, 2, 3),
    "medium": (1, 8, 6, 5, 4, 7, 2, 3),
}
COLORS = {
    "best": "#303030",
    "alternate": {
        "low": "#D32F2F",
        "medium": "#1565C0",
    },
}

mpl.rcParams.update(
    {
        "font.family": ["Times New Roman", "Times", "DejaVu Serif"],
        "font.size": 7.0,
        "axes.labelsize": 6.8,
        "axes.titlesize": 7.3,
        "xtick.labelsize": 6.0,
        "ytick.labelsize": 6.0,
        "axes.spines.right": True,
        "axes.spines.top": True,
        "axes.linewidth": 0.65,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
    }
)


def _replay_drm_actor(level: str, variant: str, order: tuple[int, ...]) -> dict:
    source_dir = V13_ROOT / "drm_ho" / level
    output_dir = OUTPUT_ROOT / "runs" / variant / level
    job = ReplayJob(
        section="priga_second_best_diagnostic",
        method_id=f"drm_ho_{variant}",
        method=f"DRM-HO ({variant} order)",
        level=level,
        source_run_dir=str(source_dir.resolve()),
        checkpoint=str((source_dir / "actor_eval_best.pth").resolve()),
        output_dir=str(output_dir.resolve()),
        order=order,
        legacy_metrics_path=(
            str((source_dir / "metrics.json").resolve())
            if variant == "best"
            else None
        ),
        legacy_history_path=str(
            (source_dir / "eval_history.json").resolve()
        ),
        actor_source=(
            f"final v13 DRM-HO eval-best actor; source=drm_ho/{level}"
        ),
    )
    return _replay_one(job)


def _load_metrics(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _positions(path: Path) -> np.ndarray:
    with np.load(path, allow_pickle=False) as payload:
        positions = np.asarray(payload["positions"], dtype=float)
    if float(np.nanmax(np.abs(positions))) <= 30.0:
        positions = positions * 100.0
    return positions[:, :2]


def _result_view(report: dict, trajectory_path: Path) -> dict:
    with np.load(trajectory_path, allow_pickle=False) as payload:
        rates = np.asarray(
            payload.get("data_rate_mb_s", []),
            dtype=float,
        )
    mean_rate = float(np.mean(rates)) if rates.size else 0.0
    task_time_s = float(report.get("task_time_s", 0.0))
    transmission_delay_s = float(
        report.get("transmission_delay_s", 0.0)
    )
    mission_complete = bool(report.get("mission_complete", False))
    return {
        "mission_complete": mission_complete,
        "qos_feasible": bool(report.get("qos_feasible", False)),
        "visited_inspection_points": int(
            report.get("visited_inspection_points", 0)
        ),
        "uploaded_mb": float(report.get("uploaded_mb", 0.0)),
        "expected_upload_mb": float(report.get("expected_upload_mb", 0.0)),
        "task_time_s": task_time_s,
        "transmission_delay_s": transmission_delay_s,
        "objective_s": (
            task_time_s + transmission_delay_s
            if mission_complete
            else None
        ),
        "max_contiguous_outage_s": float(
            report.get(
                "max_continuous_outage_s",
                report.get("outage_time_s", 0.0),
            )
        ),
        "flight_distance_m": float(report.get("flight_distance_m", 0.0)),
        "average_speed_mps": float(report.get("average_speed_mps", 0.0)),
        "mean_uplink_rate_mb_s": mean_rate,
        "boundary_violations": int(report.get("boundary_clips", 0)),
        "termination_reason": str(report.get("termination_reason", "")),
    }


def _draw_landmarks(axis) -> None:
    nodes = np.asarray(PROTOCOL.inspection_xy_m, dtype=float)
    start = np.asarray(PROTOCOL.start_xy_m, dtype=float)
    end = np.asarray(PROTOCOL.end_xy_m, dtype=float)
    axis.scatter(
        nodes[:, 0],
        nodes[:, 1],
        marker="^",
        s=30,
        facecolor="#F5F5F5",
        edgecolor="#303030",
        linewidth=0.6,
        zorder=8,
    )
    axis.scatter(
        [start[0]],
        [start[1]],
        marker="o",
        s=31,
        facecolor="#D32F2F",
        edgecolor="white",
        linewidth=0.55,
        zorder=10,
    )
    axis.scatter(
        [end[0]],
        [end[1]],
        marker="s",
        s=29,
        facecolor="#F57C00",
        edgecolor="white",
        linewidth=0.55,
        zorder=10,
    )


def _plot(records: list[dict]) -> Path:
    figure, axes = plt.subplots(
        1,
        2,
        figsize=(180 / 25.4, 91 / 25.4),
    )
    figure.subplots_adjust(
        left=0.075,
        right=0.985,
        bottom=0.13,
        top=0.88,
        wspace=0.22,
    )
    for axis, record in zip(axes, records):
        level = record["level"]
        axis.set_xlim(0.0, PROTOCOL.area_m)
        axis.set_ylim(0.0, PROTOCOL.area_m)
        axis.set_aspect("equal", adjustable="box")
        axis.set_xticks([0.0, 500.0, 1000.0, 1500.0, 2000.0])
        axis.set_yticks([0.0, 500.0, 1000.0, 1500.0, 2000.0])
        axis.set_xlabel("X (m)", labelpad=2.0)
        axis.set_ylabel("Y (m)", labelpad=2.0)
        axis.set_title(
            f"{level.capitalize()} ({PROTOCOL.payloads(level).sum():.0f} MB)",
            pad=4.0,
        )
        axis.grid(False)
        for side in ("left", "right", "bottom", "top"):
            axis.spines[side].set_visible(True)
            axis.spines[side].set_linewidth(0.65)
        _draw_landmarks(axis)
        for variant in ("best", "alternate"):
            result = record[variant]
            positions = _positions(Path(result["trajectory_path"]))
            color = (
                COLORS["best"]
                if variant == "best"
                else COLORS["alternate"][level]
            )
            axis.plot(
                positions[:, 0],
                positions[:, 1],
                color=color,
                linewidth=1.15,
                solid_capstyle="round",
                solid_joinstyle="round",
                zorder=5 if variant == "best" else 6,
            )
            if not result["metrics"]["mission_complete"]:
                axis.plot(
                    positions[-1, 0],
                    positions[-1, 1],
                    marker="x",
                    markersize=5.5,
                    markeredgewidth=1.1,
                    color="#000000",
                    linestyle="none",
                    zorder=12,
                )

        handles = [
            Line2D([], [], color=COLORS["best"], label="PRIGA best order"),
            Line2D(
                [],
                [],
                color=COLORS["alternate"][level],
                label="PRIGA second-best order",
            ),
            Line2D(
                [],
                [],
                marker="o",
                color="none",
                markerfacecolor="#D32F2F",
                markeredgecolor="white",
                label="Start",
            ),
            Line2D(
                [],
                [],
                marker="^",
                color="none",
                markerfacecolor="#F5F5F5",
                markeredgecolor="#303030",
                label="Inspection point",
            ),
            Line2D(
                [],
                [],
                marker="s",
                color="none",
                markerfacecolor="#F57C00",
                markeredgecolor="white",
                label="End",
            ),
        ]
        legend = axis.legend(
            handles=handles,
            loc="upper right",
            bbox_to_anchor=(0.986, 0.988),
            borderaxespad=0.0,
            ncol=1,
            prop=FontProperties(family="Times New Roman", size=5.1),
            frameon=True,
            fancybox=False,
            framealpha=0.84,
            facecolor="white",
            edgecolor="#A6A6A6",
            borderpad=0.18,
            labelspacing=0.08,
            handlelength=1.3,
            handletextpad=0.35,
        )
        legend.get_frame().set_linewidth(0.5)

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    stem = OUTPUT_ROOT / "drm_ho_priga_second_best_trajectories"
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
    return stem


def _plot_outage_phase(records: list[dict]) -> Path:
    figure, axes = plt.subplots(
        1,
        2,
        figsize=(180 / 25.4, 83 / 25.4),
    )
    figure.subplots_adjust(
        left=0.075,
        right=0.985,
        bottom=0.145,
        top=0.88,
        wspace=0.22,
    )
    for axis, record in zip(axes, records):
        level = record["level"]
        values = {}
        for variant in ("best", "alternate"):
            trajectory_path = Path(
                record[variant]["trajectory_path"]
            )
            with np.load(trajectory_path, allow_pickle=False) as payload:
                values[variant] = (
                    np.asarray(payload["total_outage_s"], dtype=float),
                    np.asarray(
                        payload["current_contiguous_outage_s"],
                        dtype=float,
                    ),
                )

        x_max = max(
            float(np.nanmax(cumulative))
            for cumulative, _ in values.values()
        )
        y_max = max(
            5.0,
            max(
                float(np.nanmax(contiguous))
                for _, contiguous in values.values()
            ),
        )
        axis.set_xlim(0.0, 1.04 * x_max)
        axis.set_ylim(0.0, 1.08 * y_max)
        axis.set_xlabel("Cumulative outage duration (s)", labelpad=2.0)
        axis.set_ylabel(
            "Current contiguous outage duration (s)",
            labelpad=2.0,
        )
        axis.set_title(
            f"{level.capitalize()} "
            f"({PROTOCOL.payloads(level).sum():.0f} MB)",
            pad=4.0,
        )
        axis.grid(False)
        for side in ("left", "right", "bottom", "top"):
            axis.spines[side].set_visible(True)
            axis.spines[side].set_linewidth(0.65)

        for variant in ("best", "alternate"):
            cumulative, contiguous = values[variant]
            color = (
                COLORS["best"]
                if variant == "best"
                else COLORS["alternate"][level]
            )
            axis.plot(
                cumulative,
                contiguous,
                color=color,
                linewidth=0.92,
                solid_capstyle="round",
                solid_joinstyle="round",
                label=(
                    "PRIGA best order"
                    if variant == "best"
                    else "PRIGA second-best order"
                ),
                zorder=4 if variant == "best" else 5,
            )

        axis.axhline(
            PROTOCOL.outage_budget_s,
            color="#8C8C8C",
            linewidth=0.65,
            linestyle=(0, (3.0, 2.0)),
            zorder=3,
        )
        axis.text(
            0.015,
            PROTOCOL.outage_budget_s + 0.025 * y_max,
            "QoS limit (5 s)",
            ha="left",
            va="bottom",
            fontsize=5.2,
            color="#606060",
        )
        legend = axis.legend(
            loc="upper left",
            bbox_to_anchor=(0.012, 0.988),
            borderaxespad=0.0,
            ncol=1,
            prop=FontProperties(family="Times New Roman", size=5.2),
            frameon=True,
            fancybox=False,
            framealpha=0.84,
            facecolor="white",
            edgecolor="#A6A6A6",
            borderpad=0.18,
            labelspacing=0.08,
            handlelength=1.4,
            handletextpad=0.35,
        )
        legend.get_frame().set_linewidth(0.5)

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    stem = OUTPUT_ROOT / "drm_ho_priga_outage_phase"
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
    return stem


def main() -> None:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    records = []
    for level in LEVELS:
        alternate_order = SECOND_BEST_ORDER[level]
        _replay_drm_actor(level, "best", BEST_ORDER)
        _replay_drm_actor(level, "alternate", alternate_order)
        best_metrics_path = (
            OUTPUT_ROOT / "runs" / "best" / level / "metrics.json"
        )
        alternate_metrics_path = (
            OUTPUT_ROOT / "runs" / "alternate" / level / "metrics.json"
        )
        best_trajectory_path = (
            OUTPUT_ROOT / "runs" / "best" / level / "trajectory.npz"
        )
        alternate_trajectory_path = (
            OUTPUT_ROOT / "runs" / "alternate" / level / "trajectory.npz"
        )
        best_report = _load_metrics(best_metrics_path)
        alternate_report = _load_metrics(alternate_metrics_path)
        records.append(
            {
                "level": level,
                "best": {
                    "order": list(BEST_ORDER),
                    "metrics": _result_view(
                        best_report,
                        best_trajectory_path,
                    ),
                    "trajectory_path": str(best_trajectory_path.resolve()),
                    "metrics_path": str(best_metrics_path.resolve()),
                },
                "alternate": {
                    "order": list(alternate_order),
                    "metrics": _result_view(
                        alternate_report,
                        alternate_trajectory_path,
                    ),
                    "trajectory_path": str(
                        alternate_trajectory_path.resolve()
                    ),
                    "metrics_path": str(alternate_metrics_path.resolve()),
                },
            }
        )

    trajectory_stem = _plot(records)
    outage_phase_stem = _plot_outage_phase(records)
    payload = {
        "schema_version": 1,
        "protocol_version": PROTOCOL.version,
        "contiguous_outage_mode": CONTIGUOUS_OUTAGE_MODE,
        "source_actor_bundle": str(V13_ROOT.resolve()),
        "selection": (
            "DRM-HO eval-best actors replayed without further training on "
            "the current probability-weighted PRIGA best and second-best "
            "orders."
        ),
        "retraining_performed": False,
        "trajectory_figure_stem": str(trajectory_stem.resolve()),
        "outage_phase_figure_stem": str(outage_phase_stem.resolve()),
        "records": records,
    }
    (OUTPUT_ROOT / "summary.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    with (OUTPUT_ROOT / "summary.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "level",
                "variant",
                "order",
                "mission_complete",
                "qos_feasible",
                "visited_points",
                "uploaded_mb",
                "task_time_s",
                "transmission_delay_s",
                "objective_s",
                "max_contiguous_outage_s",
                "flight_distance_m",
                "average_speed_mps",
                "mean_uplink_rate_mb_s",
                "termination_reason",
            ]
        )
        for record in records:
            for variant in ("best", "alternate"):
                result = record[variant]
                metrics = result["metrics"]
                writer.writerow(
                    [
                        record["level"],
                        variant,
                        " -> ".join(str(value) for value in result["order"]),
                        metrics["mission_complete"],
                        metrics["qos_feasible"],
                        metrics["visited_inspection_points"],
                        metrics["uploaded_mb"],
                        metrics["task_time_s"],
                        metrics["transmission_delay_s"],
                        metrics["objective_s"],
                        metrics["max_contiguous_outage_s"],
                        metrics["flight_distance_m"],
                        metrics["average_speed_mps"],
                        metrics["mean_uplink_rate_mb_s"],
                        metrics["termination_reason"],
                    ]
                )
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    print(OUTPUT_ROOT / "summary.csv")
    print(trajectory_stem.with_suffix(".pdf"))
    print(outage_phase_stem.with_suffix(".pdf"))


if __name__ == "__main__":
    main()
