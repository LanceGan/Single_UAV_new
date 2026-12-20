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

from journal.radio_map_v6 import Config

try:
    from audit_panel_alignment import require_matplotlib_panel_alignment
except ImportError:  # pragma: no cover - supplied through the figure skill
    require_matplotlib_panel_alignment = None


ROOT = Path(__file__).resolve().parent
DEFAULT_MAP_DIR = ROOT / "results" / "radio_maps_v6_b2_dense"


def _style() -> None:
    mpl.rcParams.update(
        {
            "font.family": ["Times New Roman", "Times", "DejaVu Serif"],
            "font.sans-serif": [
                "Arial",
                "Helvetica",
                "Liberation Sans",
                "DejaVu Sans",
            ],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.size": 7.0,
            "axes.labelsize": 6.6,
            "xtick.labelsize": 6.0,
            "ytick.labelsize": 6.0,
            "axes.spines.right": True,
            "axes.spines.top": True,
            "axes.linewidth": 0.65,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.major.width": 0.55,
            "ytick.major.width": 0.55,
        }
    )


def _plot_map(
    directory: Path,
    kind: str,
    *,
    value_key: str,
    colorbar_label: str,
    vmin: float | None = None,
    vmax: float | None = None,
) -> Path:
    map_path = directory / f"RadioMap_{kind}.npz"
    with np.load(map_path) as payload:
        x = np.asarray(payload["x_m"], dtype=float)
        y = np.asarray(payload["y_m"], dtype=float)
        values = np.asarray(payload[value_key], dtype=float)
        metadata = json.loads(str(payload["metadata_json"]))
    config = Config(**metadata["config"])
    if values.shape != (x.size, y.size):
        raise ValueError(
            f"{kind} map shape {values.shape} does not match grid {(y.size, x.size)}"
        )
    if not np.all(np.isfinite(values)):
        raise ValueError(f"{kind} map contains non-finite values")

    figure, axis = plt.subplots(
        1,
        1,
        figsize=(89 / 25.4, 2.78),
    )
    figure.subplots_adjust(left=0.135, bottom=0.145, right=0.795, top=0.978)
    mesh = axis.imshow(
        values,
        cmap="viridis",
        vmin=vmin,
        vmax=vmax,
        extent=(float(x[0]), float(x[-1]), float(y[0]), float(y[-1])),
        origin="lower",
        interpolation="bilinear",
        aspect="equal",
        rasterized=True,
    )
    axis.set_xlim(0, config.area_m)
    axis.set_ylim(0, config.area_m)
    ticks = [0, 500, 1000, 1500, 2000]
    axis.set_xticks(ticks)
    axis.set_yticks(ticks)
    axis.set_xlabel("X (m)", labelpad=2.0)
    axis.set_ylabel("Y (m)", labelpad=2.0)
    axis.set_aspect("equal")
    for spine in axis.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.65)
    axis.tick_params(
        axis="both",
        direction="in",
        width=0.55,
        length=2.4,
    )
    color_axis = figure.add_axes((0.835, 0.145, 0.026, 0.833))
    colorbar = figure.colorbar(mesh, cax=color_axis)
    colorbar.set_label(colorbar_label, fontsize=6.2, labelpad=3.0)
    if kind == "G2A":
        colorbar.set_ticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
        colorbar.ax.yaxis.set_major_formatter(
            mpl.ticker.FormatStrFormatter("%.1f")
        )
    else:
        colorbar.locator = mpl.ticker.MaxNLocator(nbins=6)
        colorbar.formatter = mpl.ticker.FormatStrFormatter("%.0f")
        colorbar.update_ticks()
    colorbar.ax.tick_params(labelsize=5.7, width=0.5, length=2.2)
    stem = directory / f"RadioMap_{kind}"
    figure.canvas.draw()
    if require_matplotlib_panel_alignment is None:
        raise RuntimeError("nature-figure panel alignment helper is unavailable")
    require_matplotlib_panel_alignment(
        figure,
        axes=[axis],
        panel_ids=["a"],
        exclude_axes=[color_axis],
        json_out=stem.with_suffix(".alignment.json"),
        overlay_svg=stem.with_suffix(".alignment.svg"),
        tolerance_pt=1.5,
        gutter_tolerance_pt=1.5,
        require_panel_labels=False,
        strict=True,
    )
    for suffix in (".pdf", ".svg"):
        figure.savefig(
            stem.with_suffix(suffix),
            dpi=1200,
            bbox_inches=None,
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
        pil_kwargs={"compression": "tiff_lzw"},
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
        colorbar_label="Coverage probability",
        vmin=0.0,
        vmax=1.0,
    )
    a2g_pdf = _plot_map(
        directory,
        "A2G",
        value_key="mean_snr_db",
        colorbar_label="Mean SNR (dB)",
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
