#!/usr/bin/env python3
"""Plot the current A2G-aware versus A2G-blind ablation trajectories."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.patheffects as path_effects
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from journal.final_radio_maps import FinalRadioMaps
from simulation_protocol import PROTOCOL
from trajectory_legend import (
    add_internal_legend,
    align_colorbar_to_axis,
    simplify_colorbar_ticks,
)


ROOT = Path(__file__).resolve().parent
BLIND_ROOT = (
    ROOT
    / "journal_results"
    / "e5-v25-drm-a2g-blind-ablation-short-100ep-v1"
)
AWARE_TRAJECTORY_ROOT = (
    ROOT
    / "journal_results"
    / "e5-final-v13-all-results-v1"
    / "drm_ho"
)
BLIND_TRAJECTORY_ROOT = BLIND_ROOT / "blind_eval_best_trajectories"
FIGURE_DIR = BLIND_ROOT / "figures"
SOURCE_DIR = BLIND_ROOT / "source_data"
SKILL_SCRIPTS = (
    Path.home() / ".codex" / "skills" / "nature-figure" / "scripts"
)

LEVELS = ("low", "medium", "high")
PANEL_IDS = {"low": "a", "medium": "b", "high": "c"}
LEVEL_LABELS = {"low": "Low", "medium": "Medium", "high": "High"}
METHOD_COLORS = {
    "A2G-aware": "#1565C0",
    "A2G-blind": "#C2185B",
}
LEGEND_ANCHORS = {
    "low": (0.0125, 0.2875),
    "medium": (0.0125, 0.2875),
    "high": (0.0125, 0.2875),
}

mpl.rcParams.update(
    {
        "font.family": ["Times New Roman", "Times", "DejaVu Serif"],
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.size": 7.0,
        "axes.labelsize": 7.2,
        "axes.titlesize": 7.6,
        "xtick.labelsize": 6.3,
        "ytick.labelsize": 6.3,
        "axes.linewidth": 0.7,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
    }
)


def _positions(path: Path) -> np.ndarray:
    with np.load(path, allow_pickle=False) as payload:
        if "positions_world" in payload.files:
            return np.asarray(payload["positions_world"], dtype=float) * 100.0
        positions = np.asarray(payload["positions"], dtype=float)
    if positions.size == 0:
        raise ValueError(f"empty trajectory: {path}")
    if float(np.max(np.abs(positions))) <= 30.0:
        positions *= 100.0
    return positions


def _load_record(level: str, method: str, path: Path) -> dict:
    metrics_path = (
        path.parent / "metrics.json"
        if (path.parent / "metrics.json").is_file()
        else path.with_suffix(".metrics.json")
    )
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    with np.load(path, allow_pickle=False) as payload:
        data_rate_mb_s = np.asarray(
            payload["data_rate_mb_s"],
            dtype=float,
        )
    return {
        "level": level,
        "method": method,
        "complete": bool(metrics.get("mission_complete", False)),
        "qos_feasible": bool(metrics.get("qos_feasible", False)),
        "visited_inspection_points": int(
            metrics.get("visited_inspection_points", 0)
        ),
        "expected_inspection_points": int(
            metrics.get("expected_inspection_points", 8)
        ),
        "uploaded_mb": float(metrics.get("uploaded_mb", 0.0)),
        "task_time_s": float(metrics.get("task_time_s", 0.0)),
        "transmission_delay_s": float(
            metrics.get("transmission_delay_s", 0.0)
        ),
        "max_contiguous_outage_s": float(
            metrics.get(
                "outage_time_s",
                metrics.get("max_continuous_outage_s", 0.0),
            )
        ),
        "mean_uplink_rate_mb_s": float(
            np.mean(data_rate_mb_s)
        ),
        "trajectory_path": str(path.resolve()),
    }


def load_records() -> list[dict]:
    records = []
    for level in LEVELS:
        records.append(
            _load_record(
                level,
                "A2G-aware",
                AWARE_TRAJECTORY_ROOT / level / "trajectory.npz",
            )
        )
        records.append(
            _load_record(
                level,
                "A2G-blind",
                BLIND_TRAJECTORY_ROOT / level / "trajectory.npz",
            )
        )
    return records


def _landmarks(axis) -> None:
    nodes = np.asarray(PROTOCOL.inspection_xy_m, dtype=float)
    start = np.asarray(PROTOCOL.start_xy_m, dtype=float)
    end = np.asarray(PROTOCOL.end_xy_m, dtype=float)
    axis.scatter(
        nodes[:, 0],
        nodes[:, 1],
        marker="^",
        s=31,
        facecolor="#F5F5F5",
        edgecolor="#202020",
        linewidth=0.65,
        zorder=8,
    )
    axis.scatter(
        [start[0]],
        [start[1]],
        marker="o",
        s=32,
        facecolor="#D94B3D",
        edgecolor="white",
        linewidth=0.6,
        zorder=10,
    )
    axis.scatter(
        [end[0]],
        [end[1]],
        marker="o",
        s=30,
        facecolor="#E39A35",
        edgecolor="white",
        linewidth=0.6,
        zorder=10,
    )


def _legend_handles() -> list[Line2D]:
    return [
        Line2D(
            [], [], marker="o", linestyle="none",
            markerfacecolor="#D94B3D", markeredgecolor="white",
            markeredgewidth=0.45, markersize=4.5, label="Start",
        ),
        Line2D(
            [], [], marker="^", linestyle="none",
            markerfacecolor="#202020", markeredgecolor="#202020",
            markersize=4.2, label="Inspection point",
        ),
        Line2D(
            [], [], marker="o", linestyle="none",
            markerfacecolor="#E39A35", markeredgecolor="white",
            markeredgewidth=0.45, markersize=4.3, label="End",
        ),
        Line2D(
            [], [], color=METHOD_COLORS["A2G-aware"],
            linewidth=1.15, label="A2G-aware",
        ),
        Line2D(
            [], [], color=METHOD_COLORS["A2G-blind"],
            linewidth=1.15, label="A2G-blind",
        ),
    ]


def _write_source(records: list[dict], maps: FinalRadioMaps) -> None:
    SOURCE_DIR.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {}
    rows = []
    for record in records:
        level = record["level"]
        method = "aware" if record["method"] == "A2G-aware" else "blind"
        path = Path(record["trajectory_path"])
        positions = _positions(path)
        with np.load(path, allow_pickle=False) as payload:
            time_s = np.asarray(payload["time_s"], dtype=float)
            outage_s = np.asarray(payload["outage_s"], dtype=float)
            data_rate = np.asarray(payload["data_rate_mb_s"], dtype=float)
        prefix = f"{level}_{method}"
        arrays[f"{prefix}_positions_m"] = positions
        arrays[f"{prefix}_time_s"] = time_s
        arrays[f"{prefix}_outage_s"] = outage_s
        arrays[f"{prefix}_data_rate_mb_s"] = data_rate
        for step, (point, time_value, outage_value, rate_value) in enumerate(
            zip(positions, time_s, outage_s, data_rate)
        ):
            rows.append(
                {
                    "level": level,
                    "method": record["method"],
                    "step": step,
                    "time_s": float(time_value),
                    "x_m": float(point[0]),
                    "y_m": float(point[1]),
                    "max_contiguous_outage_s": float(outage_value),
                    "data_rate_mb_s": float(rate_value),
                }
            )
    np.savez_compressed(
        SOURCE_DIR / "e3_a2g_trajectories_current.npz",
        **arrays,
    )
    with (SOURCE_DIR / "e3_a2g_trajectories_current.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (SOURCE_DIR / "e3_a2g_trajectories_current.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "protocol_version": PROTOCOL.version,
                "map": {
                    "path": str(Path(PROTOCOL.map_directory).resolve()),
                    "background": "A2G mean SNR (dB)",
                    "shape": list(maps.shape),
                },
                "records": records,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


def _save_formats(figure, stem: Path, axis, color_axis) -> None:
    sys.path.insert(0, str(SKILL_SCRIPTS))
    from audit_panel_alignment import require_matplotlib_panel_alignment

    figure.canvas.draw()
    require_matplotlib_panel_alignment(
        figure,
        axes=[axis],
        panel_ids=["a"],
        exclude_axes=[color_axis],
        json_out=stem.with_suffix(".alignment.json"),
        overlay_svg=stem.with_suffix(".alignment.svg"),
        require_panel_labels=False,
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


def write_panels(records: list[dict], maps: FinalRadioMaps) -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    for level in LEVELS:
        figure = plt.figure(figsize=(3.50, 3.78))
        axis = figure.add_axes((0.145, 0.145, 0.655, 0.745))
        mesh = axis.imshow(
            maps.a2g_mean_snr_db_grid,
            cmap="viridis",
            vmin=float(np.nanmin(maps.a2g_mean_snr_db_grid)),
            vmax=float(np.nanmax(maps.a2g_mean_snr_db_grid)),
            extent=(
                float(maps.x_m[0]),
                float(maps.x_m[-1]),
                float(maps.y_m[0]),
                float(maps.y_m[-1]),
            ),
            origin="lower",
            interpolation="bilinear",
            aspect="equal",
            rasterized=True,
            zorder=0,
        )
        _landmarks(axis)
        level_records = [
            record for record in records if record["level"] == level
        ]
        for record in level_records:
            positions = _positions(Path(record["trajectory_path"]))
            axis.plot(
                positions[:, 0],
                positions[:, 1],
                color=METHOD_COLORS[record["method"]],
                linestyle="-",
                linewidth=1.15,
                solid_capstyle="round",
                solid_joinstyle="round",
                zorder=6 if record["method"] == "A2G-aware" else 5,
            )
            if not record["complete"]:
                axis.plot(
                    positions[-1, 0],
                    positions[-1, 1],
                    marker="x",
                    markersize=6.2,
                    markeredgewidth=1.25,
                    color="#000000",
                    linestyle="none",
                    zorder=9,
                )
                axis.text(
                    positions[-1, 0] - 18,
                    positions[-1, 1] + 28,
                    (
                        f"{record['visited_inspection_points']}/"
                        f"{record['expected_inspection_points']}"
                    ),
                    color="white",
                    fontsize=6.0,
                    ha="right",
                    va="bottom",
                    path_effects=[
                        path_effects.withStroke(
                            linewidth=1.4,
                            foreground="#202020",
                        )
                    ],
                    zorder=10,
                )
        axis.set_xlim(0.0, float(PROTOCOL.area_m))
        axis.set_ylim(0.0, float(PROTOCOL.area_m))
        axis.set_aspect("equal", adjustable="box")
        axis.set_xticks([0, 500, 1000, 1500, 2000])
        axis.set_yticks([0, 500, 1000, 1500, 2000])
        axis.set_xlabel("X (m)", labelpad=2.0)
        axis.set_ylabel("Y (m)", labelpad=2.0)
        axis.set_title(
            (
                f"{LEVEL_LABELS[level]} "
                f"({PROTOCOL.payloads(level).sum():.0f} MB)"
            ),
            pad=4.5,
            fontweight="normal",
        )
        color_axis = figure.add_axes((0.835, 0.145, 0.027, 0.745))
        colorbar = figure.colorbar(mesh, cax=color_axis)
        colorbar.set_label("A2G SNR (dB)", fontsize=7.0)
        simplify_colorbar_ticks(colorbar, format_string="%.0f", nbins=6)
        colorbar.ax.tick_params(labelsize=6.2)
        add_internal_legend(
            axis,
            _legend_handles(),
            ncol=1,
            fontsize=5.15,
            loc="lower left",
            bbox_to_anchor=LEGEND_ANCHORS[level],
            framealpha=0.92,
        )
        align_colorbar_to_axis(axis, color_axis)
        stem = (
            FIGURE_DIR
            / f"e3_a2g_trajectories_v5_panel_{PANEL_IDS[level]}"
        )
        _save_formats(figure, stem, axis, color_axis)


def main() -> None:
    maps = FinalRadioMaps(PROTOCOL.map_directory)
    records = load_records()
    _write_source(records, maps)
    write_panels(records, maps)
    for level in LEVELS:
        print(
            FIGURE_DIR
            / (
                "e3_a2g_trajectories_v5_panel_"
                f"{PANEL_IDS[level]}.pdf"
            )
        )


if __name__ == "__main__":
    main()
