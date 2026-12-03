#!/usr/bin/env python3
"""Render saved G2A coverage and A2G SNR maps for publication review."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

from journal.radio_map_v6 import Config

try:
    from audit_panel_alignment import require_matplotlib_panel_alignment
except ImportError:  # pragma: no cover - supplied through the figure skill
    require_matplotlib_panel_alignment = None


ROOT = Path(__file__).resolve().parent
DEFAULT_MAP_DIR = ROOT / "results" / "radio_maps_v6_b10"


def _style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [
                "Arial",
                "Helvetica",
                "Liberation Sans",
                "DejaVu Sans",
            ],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 7.0,
            "axes.labelsize": 7.0,
            "axes.titlesize": 8.0,
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5,
            "axes.linewidth": 0.7,
        }
    )


def _plot_map(
    directory: Path,
    kind: str,
    *,
    value_key: str,
    title: str,
    colorbar_label: str,
    vmin: float | None = None,
    vmax: float | None = None,
) -> Path:
    map_path = directory / f"RadioMap_{kind}.npz"
    with np.load(map_path) as payload:
        x = np.asarray(payload["x_m"], dtype=float)
        y = np.asarray(payload["y_m"], dtype=float)
        values = np.asarray(payload[value_key], dtype=float)
        boxes = np.asarray(payload["building_boxes_m"], dtype=float)
        bs = np.asarray(payload["bs_xyz_m"], dtype=float)
        metadata = json.loads(str(payload["metadata_json"]))
    config = Config(**metadata["config"])

    figure, axis = plt.subplots(
        1,
        1,
        figsize=(3.5, 3.25),
        constrained_layout=True,
    )
    mesh = axis.pcolormesh(
        x,
        y,
        np.ma.masked_invalid(values),
        shading="nearest",
        cmap="viridis",
        vmin=vmin,
        vmax=vmax,
        rasterized=True,
    )
    for x0, y0, x1, y1, _height in boxes:
        axis.add_patch(
            Rectangle(
                (x0, y0),
                x1 - x0,
                y1 - y0,
                fill=False,
                edgecolor="white",
                linewidth=0.25,
                alpha=0.55,
            )
        )
    axis.scatter(
        bs[:, 0],
        bs[:, 1],
        marker="^",
        c="white",
        edgecolors="black",
        s=34,
        linewidth=0.5,
        zorder=5,
        label="GBS",
    )
    axis.set_xlim(0, config.area_m)
    axis.set_ylim(0, config.area_m)
    axis.set_xticks([0, 500, 1000, 1500, 2000])
    axis.set_yticks([0, 500, 1000, 1500, 2000])
    axis.set_xlabel("X (m)")
    axis.set_ylabel("Y (m)")
    axis.set_aspect("equal")
    axis.set_title(title, loc="left", pad=3)
    colorbar = figure.colorbar(
        mesh,
        ax=axis,
        fraction=0.05,
        pad=0.025,
    )
    colorbar.set_label(colorbar_label)
    axis.legend(
        loc="lower right",
        bbox_to_anchor=(1.0, 1.015),
        frameon=True,
        framealpha=1.0,
        facecolor="white",
        fancybox=False,
        edgecolor="#4A4A4A",
        fontsize=5.5,
    )

    stem = directory / f"RadioMap_{kind}"
    figure.canvas.draw()
    if require_matplotlib_panel_alignment is None:
        raise RuntimeError("nature-figure panel alignment helper is unavailable")
    require_matplotlib_panel_alignment(
        figure,
        json_out=stem.with_suffix(".alignment.json"),
        overlay_svg=stem.with_suffix(".alignment.svg"),
        tolerance_pt=1.5,
        gutter_tolerance_pt=1.5,
        require_panel_labels=False,
        exclude_axes=[colorbar.ax],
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
    return stem.with_suffix(".pdf")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=DEFAULT_MAP_DIR)
    args = parser.parse_args()
    directory = args.directory.resolve()
    _style()
    g2a_pdf = _plot_map(
        directory,
        "G2A",
        value_key="coverage_probability",
        title="G2A coverage probability",
        colorbar_label="Coverage probability",
        vmin=0.0,
        vmax=1.0,
    )
    a2g_pdf = _plot_map(
        directory,
        "A2G",
        value_key="mean_snr_db",
        title="A2G nominal SNR (dB)",
        colorbar_label="Mean-power SNR (dB)",
    )
    print(
        json.dumps(
            {
                "directory": str(directory),
                "g2a_pdf": str(g2a_pdf),
                "a2g_pdf": str(a2g_pdf),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
