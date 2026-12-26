#!/usr/bin/env python3
"""Plot DRM-HO Low/Medium/High trajectories using Lookahead-On eval-best.

Low and Medium use the retained Lookahead-On eval-best replays already used
in the latest mixed v15 E2E results. High uses the Lookahead-On eval-best
episode 125 from the win1 v15 run, replacing the Lookahead-Off High actor
currently selected in E2E.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
from pathlib import Path

os.environ.setdefault("SIMULATION_PROTOCOL_VERSION", "v15")

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
from matplotlib.lines import Line2D
import numpy as np

from journal.final_radio_maps import FinalRadioMaps
from simulation_protocol import PROTOCOL
from trajectory_legend import align_colorbar_to_axis, simplify_colorbar_ticks


ROOT = Path(__file__).resolve().parent
OUTPUT_ROOT = (
    ROOT
    / "journal_results"
    / "drm-ho-lookahead-on-all-levels-v1"
)
DATA_ROOT = OUTPUT_ROOT / "data"
FIGURE_ROOT = OUTPUT_ROOT / "figures"
QA_ROOT = OUTPUT_ROOT / "qa"
SOURCE_DATA_ROOT = OUTPUT_ROOT / "source_data"
SKILL_SCRIPTS = (
    Path.home() / ".codex" / "skills" / "nature-figure" / "scripts"
)

LEVELS = ("low", "medium", "high")
LEVEL_DISPLAY = {
    "low": "Iˡᵒʷ",
    "medium": "Iᵐᵉᵈⁱᵘᵐ",
    "high": "Iʰⁱᵍʰ",
}
LEVEL_COLORS = {
    "low": "#202020",
    "medium": "#C2185B",
    "high": "#1565C0",
}
SOURCE_PATHS = {
    "low": (
        ROOT
        / "journal_results"
        / "e1-fixed-priga-v15-evalbest-replay-v1"
        / "ca_td3"
        / "low"
    ),
    "medium": (
        ROOT
        / "journal_results"
        / "e1-fixed-priga-v15-evalbest-replay-v1"
        / "ca_td3"
        / "medium"
    ),
    "high": (
        ROOT
        / "journal_results"
        / "e3-v15-a2g-blind-ablation-v1"
        / "visible"
        / "high"
    ),
}
EXPECTED_METRICS = {
    "low": {
        "eval_best_episode": 750,
        "task_time_s": 542.3000000000001,
        "transmission_delay_s": 108.60000000000001,
        "outage_time_s": 2.447276010517117,
        "mean_upload_rate_mb_s": 2.7740722520180543,
    },
    "medium": {
        "eval_best_episode": 1150,
        "task_time_s": 653.6,
        "transmission_delay_s": 257.8,
        "outage_time_s": 4.172337203058755,
        "mean_upload_rate_mb_s": 2.7192921117942914,
    },
    "high": {
        "eval_best_episode": 125,
        "task_time_s": 683.8000000000001,
        "transmission_delay_s": 379.0,
        "outage_time_s": 4.887309248361903,
        "mean_upload_rate_mb_s": 2.6418062810103558,
    },
}
BACKGROUNDS = (
    ("g2a", "G2A coverage probability"),
    ("a2g", "A2G mean SNR (dB)"),
)

mpl.rcParams.update(
    {
        "font.family": ["Times New Roman", "Times", "DejaVu Serif"],
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.size": 7.0,
        "axes.labelsize": 6.6,
        "xtick.labelsize": 6.0,
        "ytick.labelsize": 6.0,
        "axes.spines.right": True,
        "axes.spines.top": True,
        "axes.spines.left": True,
        "axes.spines.bottom": True,
        "axes.linewidth": 0.65,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.major.width": 0.55,
        "ytick.major.width": 0.55,
        "legend.frameon": True,
    }
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _positions_m(payload) -> np.ndarray:
    if "positions_world" in payload.files:
        positions = np.asarray(payload["positions_world"], dtype=float)
        if float(np.max(np.abs(positions))) <= 30.0:
            positions = positions * 100.0
        return positions[:, :2]
    positions = np.asarray(payload["positions"], dtype=float)[:, :2]
    if float(np.max(np.abs(positions))) <= 30.0:
        positions = positions * 100.0
    return positions


def _assert_close(name: str, actual: float, expected: float) -> None:
    if not np.isclose(float(actual), float(expected), atol=5e-6, rtol=0.0):
        raise ValueError(f"{name} mismatch: {actual} != {expected}")


def _prepare_data() -> tuple[
    dict[str, dict],
    dict[str, np.ndarray],
]:
    if PROTOCOL.version != (
        "paper-final-v13-relative-high-exploration-3000ep-seed1"
    ):
        raise RuntimeError(
            "Lookahead-On trajectory assets require the v15 protocol"
        )
    DATA_ROOT.mkdir(parents=True, exist_ok=True)
    arrays: dict[str, np.ndarray] = {}
    records = {}
    for level in LEVELS:
        source = SOURCE_PATHS[level]
        target = DATA_ROOT / level
        target.mkdir(parents=True, exist_ok=True)
        for name in ("metrics.json", "trajectory.npz", "provenance.json"):
            if not (source / name).is_file():
                raise FileNotFoundError(source / name)
            shutil.copy2(source / name, target / name)
        if (source / "run_config.json").is_file():
            shutil.copy2(
                source / "run_config.json",
                target / "run_config.json",
            )

        metrics = _load_json(target / "metrics.json")
        provenance = _load_json(target / "provenance.json")
        if "lookahead-on" not in str(
            provenance.get("source_method", "")
        ).lower():
            raise ValueError(
                f"{level} is not a Lookahead-On eval-best source: "
                f"{provenance.get('source_method')}"
            )
        expected = EXPECTED_METRICS[level]
        for key in (
            "task_time_s",
            "transmission_delay_s",
            "outage_time_s",
            "mean_upload_rate_mb_s",
        ):
            _assert_close(
                f"{level}/{key}",
                metrics[key],
                expected[key],
            )
        with np.load(target / "trajectory.npz", allow_pickle=False) as payload:
            positions = _positions_m(payload)
            time_s = np.asarray(payload["time_s"], dtype=float)
            outage = np.asarray(
                payload["current_contiguous_outage_s"], dtype=float
            )
            rates = np.asarray(payload["data_rate_mb_s"], dtype=float)
        _assert_close(
            f"{level}/time-final",
            float(time_s[-1]),
            float(metrics["task_time_s"]),
        )
        _assert_close(
            f"{level}/outage-peak",
            float(np.max(outage)),
            float(metrics["outage_time_s"]),
        )
        arrays[f"{level}_positions_m"] = positions
        arrays[f"{level}_time_s"] = time_s
        arrays[f"{level}_current_contiguous_outage_s"] = outage
        arrays[f"{level}_data_rate_mb_s"] = rates
        records[level] = {
            "level": level,
            "lookahead_mode": "On",
            "eval_best_episode": expected["eval_best_episode"],
            "mission_complete": bool(metrics["mission_complete"]),
            "qos_feasible": bool(metrics["qos_feasible"]),
            "task_time_s": float(metrics["task_time_s"]),
            "transmission_delay_s": float(
                metrics["transmission_delay_s"]
            ),
            "T_plus_tau_s": float(
                metrics["task_time_s"]
                + metrics["transmission_delay_s"]
            ),
            "max_contiguous_outage_s": float(metrics["outage_time_s"]),
            "mean_upload_rate_mb_s": float(
                metrics["mean_upload_rate_mb_s"]
            ),
            "mean_uplink_rate_all_samples_mb_s": float(np.mean(rates)),
            "inspection_order": metrics["inspection_order"],
            "source_directory": str(source.resolve()),
            "source_provenance": provenance,
            "source_metrics_sha256": _sha256(target / "metrics.json"),
            "source_trajectory_sha256": _sha256(
                target / "trajectory.npz"
            ),
            "metrics_path": str((target / "metrics.json").resolve()),
            "trajectory_path": str(
                (target / "trajectory.npz").resolve()
            ),
        }
    return records, arrays


def _write_source_data(records: dict[str, dict], arrays: dict[str, np.ndarray]) -> None:
    SOURCE_DATA_ROOT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        SOURCE_DATA_ROOT / "drm_ho_lookahead_on_all_levels.npz",
        **arrays,
    )
    csv_lines = ["level,step,time_s,x_m,y_m"]
    for level in LEVELS:
        positions = arrays[f"{level}_positions_m"]
        time_s = arrays[f"{level}_time_s"]
        for index, (position, time_value) in enumerate(
            zip(positions, time_s)
        ):
            csv_lines.append(
                f"{level},{index},{float(time_value):.1f},"
                f"{float(position[0]):.6f},{float(position[1]):.6f}"
            )
    (SOURCE_DATA_ROOT / "drm_ho_lookahead_on_all_levels.csv").write_text(
        "\n".join(csv_lines) + "\n",
        encoding="utf-8",
    )
    _write_json(
        SOURCE_DATA_ROOT / "drm_ho_lookahead_on_all_levels.json",
        {
            "schema_version": 1,
            "protocol_version": PROTOCOL.version,
            "selection": (
                "DRM-HO Lookahead-On eval_best for Low, Medium, and High"
            ),
            "records": [records[level] for level in LEVELS],
        },
    )


def _draw_background(axis, maps: FinalRadioMaps, kind: str):
    if kind == "g2a":
        data = maps.g2a_coverage_probability_grid
        label = "Coverage probability"
        vmin, vmax = 0.0, 1.0
        tick_format = "%.1f"
    elif kind == "a2g":
        data = maps.a2g_mean_snr_db_grid
        label = "Mean SNR (dB)"
        vmin = float(np.nanmin(data))
        vmax = float(np.nanmax(data))
        tick_format = "%.0f"
    else:
        raise ValueError(kind)
    mesh = axis.imshow(
        data,
        cmap="viridis",
        vmin=vmin,
        vmax=vmax,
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
    return mesh, label, tick_format


def _style_axis(axis) -> None:
    axis.set_xlim(0.0, float(PROTOCOL.area_m))
    axis.set_ylim(0.0, float(PROTOCOL.area_m))
    axis.set_aspect("equal", adjustable="box")
    ticks = [0.0, 500.0, 1000.0, 1500.0, 2000.0]
    axis.set_xticks(ticks)
    axis.set_yticks(ticks)
    axis.set_xlabel("X (m)", labelpad=2.0)
    axis.set_ylabel("Y (m)", labelpad=2.0)
    axis.grid(False)
    for spine in axis.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.65)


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
        linewidth=0.60,
        zorder=8,
        rasterized=True,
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
        rasterized=True,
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
        rasterized=True,
    )


def _legend_handles() -> list[Line2D]:
    handles = [
        Line2D(
            [], [], marker="o", linestyle="none", markersize=4.0,
            markerfacecolor="#D32F2F", markeredgecolor="white",
            markeredgewidth=0.5, label="Start",
        ),
        Line2D(
            [], [], marker="^", linestyle="none", markersize=4.0,
            markerfacecolor="#303030", markeredgecolor="#303030",
            markeredgewidth=0.5, label="Inspection point",
        ),
        Line2D(
            [], [], marker="s", linestyle="none", markersize=3.7,
            markerfacecolor="#F57C00", markeredgecolor="white",
            markeredgewidth=0.5, label="End",
        ),
    ]
    for level in LEVELS:
        handles.append(
            Line2D(
                [], [], color=LEVEL_COLORS[level], linewidth=1.20,
                linestyle="-", label=LEVEL_DISPLAY[level],
            )
        )
    return handles


def _add_legend(axis) -> None:
    handles = _legend_handles()
    marker_symbols = {"o": "●", "s": "■", "^": "▲"}
    proxies = []
    colors = []
    for handle in handles:
        marker = handle.get_marker()
        if marker in marker_symbols:
            symbol = marker_symbols[marker]
            color = handle.get_markerfacecolor()
        else:
            symbol = "—"
            color = handle.get_color()
        proxy = Line2D([], [], linestyle="none", color="none")
        proxy.set_label(f"{symbol} {handle.get_label()}")
        proxies.append(proxy)
        colors.append(color)
    legend = axis.legend(
        handles=proxies,
        loc="upper right",
        bbox_to_anchor=(0.986, 0.978),
        bbox_transform=axis.transAxes,
        borderaxespad=0.0,
        ncol=2,
        prop=FontProperties(family="DejaVu Serif", size=5.15),
        frameon=True,
        fancybox=False,
        framealpha=0.88,
        facecolor="white",
        edgecolor="#A6A6A6",
        handlelength=0.0,
        handletextpad=0.0,
        columnspacing=0.55,
        borderpad=0.16,
        labelspacing=0.08,
    )
    legend.get_frame().set_linewidth(0.5)
    legend.set_zorder(20)
    for text, color in zip(legend.get_texts(), colors):
        text.set_color(color)


def _write_alignment(figure, axis, color_axis, stem: Path) -> None:
    sys.path.insert(0, str(SKILL_SCRIPTS))
    from audit_panel_alignment import require_matplotlib_panel_alignment

    QA_ROOT.mkdir(parents=True, exist_ok=True)
    qa_stem = QA_ROOT / stem.name
    figure.canvas.draw()
    require_matplotlib_panel_alignment(
        figure,
        axes=[axis],
        panel_ids=["a"],
        exclude_axes=[color_axis],
        json_out=qa_stem.with_suffix(".alignment.json"),
        overlay_svg=qa_stem.with_suffix(".alignment.svg"),
        require_panel_labels=False,
        strict=True,
    )


def _save_formats(figure, stem: Path, axis, color_axis) -> None:
    _write_alignment(figure, axis, color_axis, stem)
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


def _plot_one(
    maps: FinalRadioMaps,
    arrays: dict[str, np.ndarray],
    background: str,
) -> Path:
    figure = plt.figure(figsize=(89 / 25.4, 2.78))
    axis = figure.add_axes((0.135, 0.145, 0.660, 0.833))
    mesh, color_label, tick_format = _draw_background(
        axis, maps, background
    )
    _style_axis(axis)
    _draw_landmarks(axis)
    for index, level in enumerate(LEVELS):
        positions = arrays[f"{level}_positions_m"]
        axis.plot(
            positions[:, 0],
            positions[:, 1],
            color=LEVEL_COLORS[level],
            linewidth=1.20,
            solid_capstyle="round",
            solid_joinstyle="round",
            zorder=3.5 + index,
            rasterized=True,
        )
    _add_legend(axis)
    color_axis = figure.add_axes((0.835, 0.145, 0.026, 0.833))
    colorbar = figure.colorbar(mesh, cax=color_axis)
    colorbar.set_label(color_label, fontsize=6.2, labelpad=3.0)
    simplify_colorbar_ticks(
        colorbar,
        format_string=tick_format,
        nbins=6,
    )
    colorbar.ax.tick_params(labelsize=5.7, width=0.5, length=2.2)
    align_colorbar_to_axis(axis, color_axis)
    stem = (
        FIGURE_ROOT
        / f"e5_trajectory_drm_ho_lookahead_on_{background}"
    )
    _save_formats(figure, stem, axis, color_axis)
    return stem


def _contact_sheet(paths: list[Path], target: Path) -> None:
    from PIL import Image

    images = [Image.open(path).convert("RGB") for path in paths]
    width = sum(image.width for image in images) + 24 * (len(images) - 1)
    height = max(image.height for image in images)
    canvas = Image.new("RGB", (width, height), "white")
    x = 0
    for image in images:
        canvas.paste(image, (x, 0))
        x += image.width + 24
    canvas.save(target, dpi=(600, 600))


def main() -> None:
    records, arrays = _prepare_data()
    _write_source_data(records, arrays)
    maps = FinalRadioMaps(PROTOCOL.map_directory)
    FIGURE_ROOT.mkdir(parents=True, exist_ok=True)
    manifest = []
    paths = []
    for background, label in BACKGROUNDS:
        stem = _plot_one(maps, arrays, background)
        paths.append(stem.with_suffix(".png"))
        manifest.append(
            {
                "kind": "trajectory",
                "method_id": "drm_ho",
                "lookahead_mode": "On",
                "background": background,
                "background_label": label,
                "stem": str(stem.resolve()),
                "available_levels": list(LEVELS),
            }
        )
    _contact_sheet(
        paths,
        FIGURE_ROOT / "drm_ho_lookahead_on_all_levels_contact_sheet.png",
    )
    _write_json(
        OUTPUT_ROOT / "summary.json",
        {
            "schema_version": 1,
            "protocol_version": PROTOCOL.version,
            "experiment": (
                "DRM-HO three-level trajectories using Lookahead-On "
                "eval_best actors"
            ),
            "selection": {
                "low": "Lookahead-On eval_best, episode 750",
                "medium": "Lookahead-On eval_best, episode 1150",
                "high": "Lookahead-On eval_best, episode 125",
            },
            "records": [records[level] for level in LEVELS],
        },
    )
    _write_json(
        OUTPUT_ROOT / "figure_manifest.json",
        {
            "schema_version": 1,
            "protocol_version": PROTOCOL.version,
            "selection": "All three levels use Lookahead-On eval_best",
            "figures": manifest,
        },
    )
    (OUTPUT_ROOT / "README.md").write_text(
        "# DRM-HO Lookahead-On eval-best trajectories\n\n"
        "All three data levels use Lookahead-On eval_best actors:\n\n"
        "- Low: episode 750 (`T=542.3 s`, `tau=108.6 s`).\n"
        "- Medium: episode 1150 (`T=653.6 s`, `tau=257.8 s`).\n"
        "- High: episode 125 (`T=683.8 s`, `tau=379.0 s`).\n\n"
        "The Low/Medium trajectories are the same Lookahead-On trajectories "
        "already used in the latest mixed E2E data. High is the retained "
        "Lookahead-On alternative to the Lookahead-Off High actor selected "
        "in E2E.\n",
        encoding="utf-8",
    )
    for item in manifest:
        print(Path(item["stem"]).with_suffix(".pdf"))


if __name__ == "__main__":
    main()
