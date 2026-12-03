#!/usr/bin/env python3
"""Re-evaluate and plot the current best Mac E5 actors."""

from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import io
import json
import math
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as path_effects
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

from evaluate_policy import (
    checkpoint_paths,
    evaluate_checkpoint,
    load_run_context,
)
from journal.final_radio_maps import FinalRadioMaps
from simulation_protocol import PROTOCOL

try:
    from audit_panel_alignment import require_matplotlib_panel_alignment
except ImportError:  # pragma: no cover - rendered through the figure skill
    require_matplotlib_panel_alignment = None


ROOT = Path(__file__).resolve().parent
DEFAULT_RUN_ROOT = (
    ROOT / "journal_results" / "e5-official-v3-repair-formal" / "mac"
)
DEFAULT_OUTPUT = DEFAULT_RUN_ROOT / "analysis" / "eval_best_trajectories"


@dataclass(frozen=True)
class RunSpec:
    run_id: str
    pipeline_id: str
    method: str
    level: str
    relative_run_dir: str
    color: str


RUNS = (
    RunSpec(
        "communication_low",
        "communication_tsp_ca_td3",
        "Communication-TSP + CA-TD3",
        "low",
        "communication_tsp_ca_td3/baseline/low/td3_bc",
        "#236D86",
    ),
    RunSpec(
        "communication_medium",
        "communication_tsp_ca_td3",
        "Communication-TSP + CA-TD3",
        "medium",
        "communication_tsp_ca_td3/baseline/medium/td3_bc",
        "#236D86",
    ),
    RunSpec(
        "communication_high",
        "communication_tsp_ca_td3",
        "Communication-TSP + CA-TD3",
        "high",
        "communication_tsp_ca_td3/baseline/high/td3_bc",
        "#236D86",
    ),
    RunSpec(
        "eega_low",
        "eega_td3",
        "EEGA + TD3",
        "low",
        "eega_td3/baseline/low/td3",
        "#708A68",
    ),
    RunSpec(
        "eega_medium",
        "eega_td3",
        "EEGA + TD3",
        "medium",
        "eega_td3/baseline/medium/td3",
        "#708A68",
    ),
    RunSpec(
        "eega_high",
        "eega_td3",
        "EEGA + TD3",
        "high",
        "eega_td3/baseline/high/td3",
        "#708A68",
    ),
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _objective(report: dict, w1: float = 0.5, w2: float = 0.5) -> float:
    return 2.0 * (
        float(w1) * float(report["task_time_s"])
        + float(w2) * float(report["transmission_delay_s"])
    )


def _best_record(run_dir: Path) -> dict:
    payload = _load_json(run_dir / "eval_history.json")
    best = payload.get("eval_best") or payload.get("best")
    if not isinstance(best, dict) or not best:
        raise ValueError(f"eval_history.json has no eval_best: {run_dir}")
    return best


def _snapshot_best_actor(run_dir: Path, target: Path) -> tuple[Path, dict, dict]:
    """Copy one consistent eval_best actor/history snapshot."""
    last_error = None
    for _ in range(5):
        before = _best_record(run_dir)
        config = _load_json(run_dir / "run_config.json")
        paths = checkpoint_paths(
            run_dir,
            str(config["algorithm"]),
            int(config["episodes"]),
        )
        actor = paths.get("eval_best")
        if actor is None or not actor.is_file():
            raise FileNotFoundError(f"eval_best actor missing: {run_dir}")
        target.mkdir(parents=True, exist_ok=True)
        actor_copy = target / "actor_eval_best" / actor.suffix
        actor_copy.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(actor, actor_copy)
        shutil.copy2(run_dir / "run_config.json", target / "run_config.json")
        shutil.copy2(run_dir / "eval_history.json", target / "eval_history.json")
        after = _best_record(target)
        if (
            before.get("episode") == after.get("episode")
            and _canonical(before) == _canonical(after)
        ):
            return actor_copy, config, after
        last_error = RuntimeError(
            f"eval_best changed while snapshotting: {run_dir}"
        )
    raise last_error or RuntimeError(f"failed to snapshot {run_dir}")


def _canonical(payload: dict) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def _assert_report_matches_saved(report: dict, saved: dict) -> None:
    checks = (
        ("task_time_s", 1e-6),
        ("transmission_delay_s", 1e-6),
        ("uploaded_mb", 1e-6),
        ("outage_time_s", 1e-6),
    )
    for key, tolerance in checks:
        if not math.isclose(
            float(report[key]),
            float(saved[key]),
            rel_tol=0.0,
            abs_tol=tolerance,
        ):
            raise RuntimeError(
                f"re-evaluation mismatch for {key}: "
                f"{report[key]} != {saved[key]}"
            )
    for key in (
        "visited_inspection_points",
        "expected_inspection_points",
        "mission_complete",
        "qos_feasible",
        "termination_reason",
    ):
        if report.get(key) != saved.get(key):
            raise RuntimeError(
                f"re-evaluation mismatch for {key}: "
                f"{report.get(key)!r} != {saved.get(key)!r}"
            )


def _style() -> None:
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
            "axes.labelsize": 7.0,
            "axes.titlesize": 7.2,
            "legend.fontsize": 5.5,
            "xtick.labelsize": 6.3,
            "ytick.labelsize": 6.3,
            "axes.spines.right": False,
            "axes.spines.top": False,
            "axes.linewidth": 0.7,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "legend.frameon": True,
            "legend.framealpha": 0.72,
            "legend.fancybox": False,
            "legend.edgecolor": "#4A4A4A",
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "lines.solid_capstyle": "round",
        }
    )


def _panel_label(axis, label: str) -> None:
    axis.text(
        0.018,
        0.978,
        label,
        transform=axis.transAxes,
        ha="left",
        va="top",
        fontsize=8.0,
        fontweight="bold",
        color="white",
        path_effects=[
            path_effects.withStroke(linewidth=1.4, foreground="#202020")
        ],
        zorder=12,
    )


def _draw_panel(
    axis,
    *,
    x_grid,
    y_grid,
    background,
    title,
    colorbar_label,
    vmin,
    vmax,
    positions,
    order,
    users,
    color,
):
    mesh = axis.pcolormesh(
        x_grid,
        y_grid,
        background,
        shading="auto",
        cmap="viridis",
        vmin=vmin,
        vmax=vmax,
        rasterized=True,
    )
    axis.plot(
        positions[:, 0],
        positions[:, 1],
        color="#202020",
        linewidth=2.4,
        alpha=0.35,
        zorder=3,
    )
    axis.plot(
        positions[:, 0],
        positions[:, 1],
        color=color,
        linewidth=1.45,
        zorder=4,
    )
    axis.scatter(
        users[:, 0],
        users[:, 1],
        marker="^",
        s=24,
        color="#202020",
        edgecolor="white",
        linewidth=0.45,
        zorder=7,
    )
    axis.scatter(
        *PROTOCOL.start_xy_m,
        marker="o",
        s=34,
        color="#D94B3D",
        edgecolor="white",
        linewidth=0.55,
        zorder=8,
    )
    axis.scatter(
        *PROTOCOL.end_xy_m,
        marker="o",
        s=36,
        color="#E39A35",
        edgecolor="white",
        linewidth=0.55,
        zorder=8,
    )
    for visit_number, node_index in enumerate(order, start=1):
        point = users[int(node_index) - 1]
        axis.annotate(
            str(visit_number),
            point,
            xytext=(3, 4),
            textcoords="offset points",
            color="white",
            fontsize=5.8,
            fontweight="bold",
            path_effects=[
                path_effects.withStroke(linewidth=1.0, foreground="#202020")
            ],
            zorder=9,
        )
    axis.set_xlim(0, PROTOCOL.world_length)
    axis.set_ylim(0, PROTOCOL.world_length)
    axis.set_xticks([0, 500, 1000, 1500, 2000])
    axis.set_yticks([0, 500, 1000, 1500, 2000])
    axis.set_xlabel("X (m)")
    axis.set_ylabel("Y (m)")
    axis.set_aspect("equal")
    axis.set_title(title, loc="left", pad=3)
    axis.add_patch(
        Rectangle(
            (0.61, 0.72),
            0.37,
            0.255,
            transform=axis.transAxes,
            facecolor="white",
            edgecolor="#4A4A4A",
            linewidth=0.45,
            alpha=0.78,
            zorder=10,
        )
    )
    for y_position, label, text_color in (
        (0.925, "Best trajectory", color),
        (0.875, "Inspection", "#202020"),
        (0.825, "Start", "#D94B3D"),
        (0.775, "End", "#E39A35"),
    ):
        axis.text(
            0.958,
            y_position,
            label,
            transform=axis.transAxes,
            ha="right",
            va="center",
            color=text_color,
            fontfamily="Times New Roman",
            fontsize=5.2,
            zorder=11,
        )
    return mesh


def _save_figure(
    *,
    run: RunSpec,
    report: dict,
    trace: dict,
    output_dir: Path,
) -> tuple[Path, Path]:
    maps = FinalRadioMaps(PROTOCOL.map_directory)
    users = np.asarray(PROTOCOL.inspection_xy_m, dtype=float)
    positions = np.asarray(trace["positions"], dtype=float) * 100.0
    figure, axes = plt.subplots(
        1,
        2,
        figsize=(7.2, 3.55),
        constrained_layout=True,
    )
    coverage = 1.0 - np.asarray(maps.g2a_outage_probability_grid)
    snr = np.asarray(maps.a2g_mean_snr_db_grid)
    coverage_mesh = _draw_panel(
        axes[0],
        x_grid=maps.x_m,
        y_grid=maps.y_m,
        background=coverage,
        title="G2A coverage probability",
        colorbar_label="Coverage probability",
        vmin=0.0,
        vmax=1.0,
        positions=positions,
        order=report["inspection_order"],
        users=users,
        color=run.color,
    )
    snr_mesh = _draw_panel(
        axes[1],
        x_grid=maps.x_m,
        y_grid=maps.y_m,
        background=snr,
        title="A2G mean SNR",
        colorbar_label="Mean SNR (dB)",
        vmin=float(np.min(snr)),
        vmax=float(np.max(snr)),
        positions=positions,
        order=report["inspection_order"],
        users=users,
        color=run.color,
    )
    coverage_bar = figure.colorbar(
        coverage_mesh,
        ax=axes[0],
        fraction=0.046,
        pad=0.025,
    )
    coverage_bar.set_label("Coverage probability")
    snr_bar = figure.colorbar(
        snr_mesh,
        ax=axes[1],
        fraction=0.046,
        pad=0.025,
    )
    snr_bar.set_label("Mean SNR (dB)")
    objective = _objective(report)
    status = "QoS feasible" if report["qos_feasible"] else "QoS infeasible"
    figure.suptitle(
        f"{run.method} | {run.level.capitalize()} | "
        f"eval ep{report['episode']} | J=T+tau={objective:.1f} s | {status}",
        fontsize=7.4,
    )
    _panel_label(axes[0], "a")
    _panel_label(axes[1], "b")
    if require_matplotlib_panel_alignment is None:
        raise RuntimeError("nature-figure panel alignment helper is unavailable")
    stem = output_dir / f"{run.run_id}_eval_best"
    figure.canvas.draw()
    require_matplotlib_panel_alignment(
        figure,
        json_out=stem.with_suffix(".alignment.json"),
        overlay_svg=stem.with_suffix(".alignment.svg"),
        tolerance_pt=1.5,
        gutter_tolerance_pt=1.5,
        require_panel_labels=True,
        exclude_axes=[coverage_bar.ax, snr_bar.ax],
        strict=True,
    )
    for suffix in (".pdf", ".svg"):
        figure.savefig(
            stem.with_suffix(suffix),
            bbox_inches=None,
            metadata={"Title": stem.name},
        )
    figure.savefig(
        stem.with_suffix(".png"),
        dpi=600,
        bbox_inches=None,
    )
    figure.savefig(
        stem.with_suffix(".tiff"),
        dpi=600,
        bbox_inches=None,
    )
    plt.close(figure)
    data_path = output_dir / f"{run.run_id}_eval_best_data.npz"
    np.savez(data_path, **trace)
    return stem.with_suffix(".pdf"), data_path


def _save_time_series_figure(
    *,
    run: RunSpec,
    report: dict,
    trace: dict,
    output_dir: Path,
) -> Path:
    time_s = np.asarray(trace["time_s"], dtype=float)
    rate = np.asarray(trace["data_rate_mb_s"], dtype=float)
    outage_probability = np.asarray(
        trace["g2a_outage_probability"],
        dtype=float,
    )
    contiguous_outage = np.asarray(
        trace["current_contiguous_outage_s"],
        dtype=float,
    )
    lengths = {
        len(time_s),
        len(rate),
        len(outage_probability),
        len(contiguous_outage),
    }
    if len(lengths) != 1:
        raise ValueError("time-series arrays have inconsistent lengths")

    figure, axes = plt.subplots(
        3,
        1,
        figsize=(6.8, 5.8),
        sharex=True,
        constrained_layout=True,
    )
    axes[0].plot(time_s, rate, color=run.color, linewidth=0.9)
    axes[0].set_ylabel("Uplink rate (MB/s)")
    axes[1].plot(
        time_s,
        outage_probability,
        color="#A14A76",
        linewidth=0.9,
    )
    axes[1].axhline(
        PROTOCOL.outage_probability_threshold,
        color="#6B7280",
        linewidth=0.7,
        linestyle="--",
    )
    axes[1].set_ylabel("G2A outage\nprobability")
    axes[2].plot(
        time_s,
        contiguous_outage,
        color="#B85C38",
        linewidth=0.9,
    )
    axes[2].axhline(
        float(report["outage_limit_s"]),
        color="#6B7280",
        linewidth=0.7,
        linestyle="--",
    )
    axes[2].set_ylabel("Current contiguous\noutage (s)")
    axes[2].set_xlabel("Flight time (s)")
    for label, axis in zip(("a", "b", "c"), axes):
        axis.annotate(
            label,
            xy=(0.0, 1.0),
            xycoords="axes fraction",
            xytext=(-12.0, 5.0),
            textcoords="offset points",
            ha="right",
            va="bottom",
            fontsize=8.0,
            fontweight="bold",
            color="#202020",
        )
        axis.grid(axis="y", color="#D9D9D9", linewidth=0.4, alpha=0.7)
    figure.suptitle(
        f"{run.method} | {run.level.capitalize()} | "
        f"eval ep{report['episode']} | time series",
        fontsize=7.4,
    )
    if require_matplotlib_panel_alignment is not None:
        stem = output_dir / f"{run.run_id}_eval_best_time_series"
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
    else:
        stem = output_dir / f"{run.run_id}_eval_best_time_series"
    for suffix in (".pdf", ".svg"):
        figure.savefig(
            stem.with_suffix(suffix),
            bbox_inches=None,
            metadata={"Title": stem.name},
        )
    figure.savefig(stem.with_suffix(".png"), dpi=600, bbox_inches=None)
    figure.savefig(stem.with_suffix(".tiff"), dpi=600, bbox_inches=None)
    plt.close(figure)
    return stem.with_suffix(".pdf")


def _process_run(run: RunSpec, run_root: Path, output_dir: Path) -> dict:
    source_run = run_root / run.relative_run_dir
    with tempfile.TemporaryDirectory(
        prefix=f"e5-eval-best-{run.run_id}-"
    ) as temporary:
        snapshot = Path(temporary)
        actor, config, saved = _snapshot_best_actor(source_run, snapshot)
        context = load_run_context(snapshot)
        with contextlib.redirect_stdout(io.StringIO()):
            report, trace = evaluate_checkpoint(context, actor)
        report["episode"] = int(saved["episode"])
        _assert_report_matches_saved(report, saved)
        figure_path, data_path = _save_figure(
            run=run,
            report=report,
            trace=trace,
            output_dir=output_dir,
        )
        time_series_path = _save_time_series_figure(
            run=run,
            report=report,
            trace=trace,
            output_dir=output_dir,
        )
    objective = _objective(report)
    rates = np.asarray(trace["data_rate_mb_s"], dtype=float)[1:]
    outage_probability = np.asarray(
        trace["g2a_outage_probability"],
        dtype=float,
    )
    return {
        "run_id": run.run_id,
        "pipeline_id": run.pipeline_id,
        "method": run.method,
        "level": run.level,
        "best_episode": int(report["episode"]),
        "objective_formula": "2*(0.5*T+0.5*tau)=T+tau",
        "objective_s": objective,
        "task_time_s": float(report["task_time_s"]),
        "transmission_delay_s": float(report["transmission_delay_s"]),
        "mission_complete": bool(report["mission_complete"]),
        "qos_feasible": bool(report["qos_feasible"]),
        "visited_inspection_points": int(
            report["visited_inspection_points"]
        ),
        "uploaded_mb": float(report["uploaded_mb"]),
        "expected_upload_mb": float(report["expected_upload_mb"]),
        "max_contiguous_outage_s": float(report["outage_time_s"]),
        "mean_uplink_rate_mb_s": float(np.mean(rates)),
        "max_uplink_rate_mb_s": float(np.max(rates)),
        "mean_g2a_outage_probability": float(
            np.mean(outage_probability)
        ),
        "max_g2a_outage_probability": float(
            np.max(outage_probability)
        ),
        "termination_reason": report["termination_reason"],
        "inspection_order": list(report["inspection_order"]),
        "source_run_dir": str(source_run.resolve()),
        "checkpoint_sha256": _sha256(
            checkpoint_paths(
                source_run,
                str(config["algorithm"]),
                int(config["episodes"]),
            )["eval_best"]
        ),
        "trajectory_data": str(data_path.resolve()),
        "figure_pdf": str(figure_path.resolve()),
        "time_series_pdf": str(time_series_path.resolve()),
    }


def _write_summary(records: list[dict], output_dir: Path) -> None:
    payload = {
        "schema": "e5-mac-eval-best-trajectory-summary-v1",
        "protocol_version": PROTOCOL.version,
        "source_run_root": str(DEFAULT_RUN_ROOT.resolve()),
        "records": records,
    }
    (output_dir / "eval_best_summary.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    columns = (
        "run_id",
        "method",
        "level",
        "best_episode",
        "task_time_s",
        "transmission_delay_s",
        "objective_s",
        "mission_complete",
        "qos_feasible",
        "visited_inspection_points",
        "uploaded_mb",
        "expected_upload_mb",
        "max_contiguous_outage_s",
        "mean_uplink_rate_mb_s",
        "max_uplink_rate_mb_s",
        "mean_g2a_outage_probability",
        "max_g2a_outage_probability",
        "termination_reason",
        "inspection_order",
        "checkpoint_sha256",
        "trajectory_data",
        "figure_pdf",
        "time_series_pdf",
        "source_run_dir",
    )
    with (output_dir / "eval_best_summary.csv").open(
        "w",
        encoding="utf-8",
        newline="",
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        for record in records:
            row = {key: record.get(key) for key in columns}
            row["inspection_order"] = "-".join(
                str(node) for node in record["inspection_order"]
            )
            writer.writerow(row)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, default=DEFAULT_RUN_ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--run",
        action="append",
        choices=tuple(run.run_id for run in RUNS),
        help="render only selected run IDs; repeat to select several",
    )
    args = parser.parse_args()
    run_root = args.run_root.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    _style()
    selected = set(args.run or ())
    selected_runs = [
        run for run in RUNS if not selected or run.run_id in selected
    ]
    records = [
        _process_run(run, run_root, output)
        for run in selected_runs
    ]
    _write_summary(records, output)
    print(
        json.dumps(
            {
                "output": str(output),
                "records": len(records),
                "summary_json": str(output / "eval_best_summary.json"),
                "summary_csv": str(output / "eval_best_summary.csv"),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
