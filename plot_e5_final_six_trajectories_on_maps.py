#!/usr/bin/env python3
"""Overlay the six final E5 trajectory figures on G2A and A2G maps."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from journal.final_radio_maps import FinalRadioMaps
from plot_e5_final_six_trajectories import (
    DATA_DIR,
    METHOD_DISPLAY,
    METHOD_IDS,
    _compact_internal_legend,
    _draw_method,
    _legend_handles,
    _load_summary,
    _slug,
    _style_axis,
)
from simulation_protocol import PROTOCOL
from trajectory_legend import (
    align_colorbar_to_axis,
    simplify_colorbar_ticks,
)

mpl.rcParams.update(
    {
        "font.family": ["Times New Roman", "Times", "DejaVu Serif"],
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.size": 7.0,
    }
)


ROOT = Path(__file__).resolve().parent
FIGURE_DIR = DATA_DIR / "figures" / "map_backgrounds"
QA_DIR = DATA_DIR / "qa" / "map_backgrounds"
SKILL_SCRIPTS = (
    Path.home() / ".codex" / "skills" / "nature-figure" / "scripts"
)
BACKGROUNDS = (
    ("g2a", "G2A coverage probability"),
    ("a2g", "A2G mean SNR (dB)"),
)


def _draw_background(axis, maps: FinalRadioMaps, kind: str):
    extent = (
        float(maps.x_m[0]),
        float(maps.x_m[-1]),
        float(maps.y_m[0]),
        float(maps.y_m[-1]),
    )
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
        raise ValueError(f"unknown background: {kind}")
    mesh = axis.imshow(
        data,
        cmap="viridis",
        vmin=vmin,
        vmax=vmax,
        extent=extent,
        origin="lower",
        interpolation="bilinear",
        aspect="equal",
        rasterized=True,
        zorder=0,
    )
    return mesh, label, tick_format


def _save_formats(figure, stem: Path, axis, color_axis) -> None:
    sys.path.insert(0, str(SKILL_SCRIPTS))
    from audit_panel_alignment import require_matplotlib_panel_alignment

    qa_stem = QA_DIR / stem.name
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
    figure.savefig(stem.with_suffix(".pdf"), bbox_inches=None)
    figure.savefig(stem.with_suffix(".svg"), bbox_inches=None)
    figure.savefig(stem.with_suffix(".png"), dpi=600, bbox_inches=None)
    figure.savefig(
        stem.with_suffix(".tiff"),
        dpi=600,
        bbox_inches=None,
        pil_kwargs={"compression": "tiff_lzw"},
    )
    plt.close(figure)


def _plot_one(
    maps: FinalRadioMaps,
    method: str,
    records: dict[str, dict],
    background: str,
) -> Path:
    figure = plt.figure(figsize=(3.50, 3.90))
    axis = figure.add_axes((0.145, 0.145, 0.655, 0.745))
    mesh, color_label, tick_format = _draw_background(axis, maps, background)
    _style_axis(axis, METHOD_DISPLAY[method])
    _draw_method(axis, method, records)
    _compact_internal_legend(axis, _legend_handles(records))
    color_axis = figure.add_axes((0.835, 0.145, 0.027, 0.745))
    colorbar = figure.colorbar(mesh, cax=color_axis)
    colorbar.set_label(color_label, fontsize=6.8)
    simplify_colorbar_ticks(
        colorbar,
        format_string=tick_format,
        nbins=6,
    )
    colorbar.ax.tick_params(labelsize=6.0)
    align_colorbar_to_axis(axis, color_axis)
    stem = FIGURE_DIR / (
        f"e5_trajectory_{_slug(method)}_{background}"
    )
    _save_formats(figure, stem, axis, color_axis)
    return stem


def main() -> None:
    payload, grouped = _load_summary()
    maps = FinalRadioMaps(PROTOCOL.map_directory)
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    QA_DIR.mkdir(parents=True, exist_ok=True)
    manifest = []
    for method in METHOD_IDS:
        for background, description in BACKGROUNDS:
            stem = _plot_one(
                maps,
                method,
                grouped[method],
                background,
            )
            manifest.append(
                {
                    "method": METHOD_DISPLAY[method],
                    "background": description,
                    "stem": str(stem.resolve()),
                }
            )
    (FIGURE_DIR / "figure_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "source_summary": str(
                    (DATA_DIR / "summary.json").resolve()
                ),
                "backgrounds": {
                    "g2a": "G2A coverage probability",
                    "a2g": "A2G mean SNR in dB",
                },
                "figures": manifest,
                "selection_rule": payload["selection_rule"],
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    for item in manifest:
        print(Path(item["stem"]).with_suffix(".pdf"))


if __name__ == "__main__":
    main()
