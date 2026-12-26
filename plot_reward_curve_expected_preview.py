#!/usr/bin/env python3
"""Create clearly labelled illustrative reward-curve previews.

The arrays produced by this script are synthetic previews for visual
discussion only.  They are not training measurements and must not be used as
paper results.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


ROOT = Path(__file__).resolve().parent
SOURCE_ROOT = (
    ROOT
    / "journal_results"
    / "v15-icc-formal-3000-v2"
    / "e2e_reward_curves_v1"
    / "source_data"
)
OUTPUT_ROOT = (
    ROOT
    / "journal_results"
    / "reward-curve-expected-preview-v1"
)
FIGURE_ROOT = OUTPUT_ROOT / "figures"
SOURCE_OUT = OUTPUT_ROOT / "source_data"
QA_ROOT = OUTPUT_ROOT / "qa"
SKILL_SCRIPTS = (
    Path.home() / ".codex" / "skills" / "nature-figure" / "scripts"
)

LEVELS = ("low", "medium", "high")
ALGORITHMS = ("drm_ho", "eega_td3", "capud_ppo", "sa_d3qn")
LABELS = {
    "drm_ho": "DRM-HO",
    "eega_td3": "Algorithm in [33]",
    "capud_ppo": "Algorithm in [34]",
    "sa_d3qn": "Algorithm in [35]",
}
COLORS = {
    "drm_ho": "#B33A3A",
    "eega_td3": "#2467A8",
    "capud_ppo": "#8A5A9E",
    "sa_d3qn": "#31866D",
}
WINDOW = 5
EPISODES = 3000
RISE_END = 600
X_LEFT_PAD = 50.0

# start/plateau/noise values are illustrative only.
PREVIEW_PARAMETERS = {
    "low": {
        "drm_ho": dict(
            start=-1350.0, plateau=1750.0, center=280.0,
            width=65.0, noise_start=80.0, noise_end=30.0,
            late_gain=70.0,
        ),
        "eega_td3": dict(
            start=-2200.0, plateau=900.0, center=365.0,
            width=90.0, noise_start=140.0, noise_end=55.0,
            late_gain=35.0,
        ),
        "capud_ppo": dict(
            start=-2650.0, plateau=1280.0, center=385.0,
            width=80.0, noise_start=150.0, noise_end=55.0,
            late_gain=40.0,
        ),
        "sa_d3qn": dict(
            start=-1800.0, plateau=1080.0, center=350.0,
            width=95.0, noise_start=100.0, noise_end=38.0,
            late_gain=30.0,
        ),
    },
    "medium": {
        "drm_ho": dict(
            start=-1550.0, plateau=1700.0, center=295.0,
            width=70.0, noise_start=90.0, noise_end=32.0,
            late_gain=65.0,
        ),
        "eega_td3": dict(
            start=-2350.0, plateau=850.0, center=385.0,
            width=95.0, noise_start=150.0, noise_end=60.0,
            late_gain=30.0,
        ),
        "capud_ppo": dict(
            start=-2800.0, plateau=1220.0, center=400.0,
            width=85.0, noise_start=160.0, noise_end=60.0,
            late_gain=40.0,
        ),
        "sa_d3qn": dict(
            start=-1900.0, plateau=1020.0, center=365.0,
            width=100.0, noise_start=110.0, noise_end=42.0,
            late_gain=30.0,
        ),
    },
    "high": {
        "drm_ho": dict(
            start=-1750.0, plateau=1550.0, center=320.0,
            width=75.0, noise_start=100.0, noise_end=36.0,
            late_gain=60.0,
        ),
        "eega_td3": dict(
            start=-2500.0, plateau=780.0, center=410.0,
            width=100.0, noise_start=165.0, noise_end=65.0,
            late_gain=25.0,
        ),
        "capud_ppo": dict(
            start=-3000.0, plateau=1120.0, center=425.0,
            width=90.0, noise_start=175.0, noise_end=65.0,
            late_gain=35.0,
        ),
        "sa_d3qn": dict(
            start=-2050.0, plateau=940.0, center=390.0,
            width=105.0, noise_start=120.0, noise_end=46.0,
            late_gain=28.0,
        ),
    },
}

mpl.rcParams.update(
    {
        "font.family": ["Times New Roman", "Times", "DejaVu Serif"],
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "font.size": 6.8,
        "axes.labelsize": 6.6,
        "xtick.labelsize": 5.9,
        "ytick.labelsize": 5.9,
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


def _trailing_mean(values: np.ndarray, window: int) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    result = np.empty_like(values)
    total = 0.0
    for index, value in enumerate(values):
        total += value
        if index >= window:
            total -= values[index - window]
        result[index] = total / min(index + 1, window)
    return result


def _centered_moving_mean(values: np.ndarray, window: int) -> np.ndarray:
    half = window // 2
    padded = np.pad(values, (half, half), mode="edge")
    kernel = np.ones(window, dtype=float) / float(window)
    return np.convolve(padded, kernel, mode="valid")


def _smoothstep(values: np.ndarray) -> np.ndarray:
    values = np.clip(np.asarray(values, dtype=float), 0.0, 1.0)
    return values * values * (3.0 - 2.0 * values)


def _residual_shape(
    source_rewards: np.ndarray,
) -> np.ndarray:
    lower, upper = np.percentile(source_rewards, [1.0, 99.0])
    clipped = np.clip(source_rewards, lower, upper)
    smooth = _trailing_mean(clipped, WINDOW)
    trend = _centered_moving_mean(smooth, 101)
    residual = smooth - trend
    median = float(np.median(residual))
    mad = float(np.median(np.abs(residual - median)))
    if mad <= 1e-12:
        return np.zeros_like(residual)
    zscore = (residual - median) / (1.4826 * mad)
    return np.clip(zscore, -1.85, 1.85)


def _build_curve(
    level: str,
    algorithm: str,
) -> tuple[np.ndarray, np.ndarray, dict]:
    archive = np.load(
        SOURCE_ROOT / f"v15_icc_e2e_reward_{level}.npz",
        allow_pickle=False,
    )
    with archive:
        source = np.asarray(
            archive[f"{algorithm}_episode_reward"],
            dtype=float,
        )
    if source.shape != (EPISODES,):
        raise ValueError(f"{level}/{algorithm}: unexpected source shape")
    episodes = np.arange(1, EPISODES + 1, dtype=int)
    params = PREVIEW_PARAMETERS[level][algorithm]

    logistic = 1.0 / (
        1.0
        + np.exp(
            -(episodes - params["center"]) / params["width"]
        )
    )
    early = np.clip(
        (logistic - logistic[0])
        / (logistic[RISE_END - 1] - logistic[0]),
        0.0,
        1.0,
    )
    late = _smoothstep(
        (episodes - RISE_END) / float(EPISODES - RISE_END)
    )
    trend = (
        params["start"]
        + (params["plateau"] - params["start"]) * early
        + params["late_gain"] * late
    )

    learned_fraction = _smoothstep(
        (episodes - 1) / float(RISE_END - 1)
    )
    noise_amplitude = (
        params["noise_end"]
        + (params["noise_start"] - params["noise_end"])
        * (1.0 - learned_fraction) ** 1.25
    )
    raw = trend + noise_amplitude * _residual_shape(source)
    moving_average = _trailing_mean(raw, WINDOW)
    metadata = {
        **params,
        "center_episode": params["center"],
        "logistic_width_episodes": params["width"],
        "rise_end_episode": RISE_END,
        "moving_average_window_episodes": WINDOW,
        "first_episode_reward": float(raw[0]),
        "moving_average_at_episode_600": float(
            moving_average[RISE_END - 1]
        ),
        "final_moving_average": float(moving_average[-1]),
        "illustrative_only": True,
    }
    return raw, moving_average, metadata


def _alignment_and_save(
    figure,
    stem: Path,
    *,
    axis,
) -> None:
    sys.path.insert(0, str(SKILL_SCRIPTS))
    from audit_panel_alignment import require_matplotlib_panel_alignment

    QA_ROOT.mkdir(parents=True, exist_ok=True)
    require_matplotlib_panel_alignment(
        figure,
        axes=[axis],
        panel_ids=["a"],
        json_out=QA_ROOT / f"{stem.name}.alignment.json",
        overlay_svg=QA_ROOT / f"{stem.name}.alignment.svg",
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


def _plot_level(
    level: str,
    curves: dict[str, dict],
) -> Path:
    figure, axis = plt.subplots(1, 1, figsize=(3.55, 2.85))
    figure.subplots_adjust(
        left=0.175,
        right=0.988,
        bottom=0.18,
        top=0.975,
    )
    handles = []
    for algorithm in ALGORITHMS:
        data = curves[algorithm]
        axis.plot(
            data["episode"],
            data["moving_average"],
            color=COLORS[algorithm],
            linewidth=1.25,
            solid_capstyle="round",
            solid_joinstyle="round",
            zorder=3,
        )
        handles.append(
            Line2D(
                [],
                [],
                color=COLORS[algorithm],
                linewidth=1.25,
                label=LABELS[algorithm],
            )
        )
    axis.axhline(
        0.0,
        color="#D0D0D0",
        linewidth=0.50,
        zorder=0,
    )
    axis.set_xlim(-X_LEFT_PAD, float(EPISODES))
    axis.set_xticks([0, 500, 1000, 1500, 2000, 2500, 3000])
    axis.set_ylim(-3300.0, 2500.0)
    axis.set_yticks([-3000, -2000, -1000, 0, 1000, 2000])
    axis.set_xlabel("Training episode", labelpad=2.0)
    axis.set_ylabel("Illustrative episode reward", labelpad=3.0)
    axis.grid(False)
    axis.text(
        0.012,
        0.985,
        "Illustrative preview - not measured data",
        transform=axis.transAxes,
        ha="left",
        va="top",
        fontsize=5.2,
        color="#666666",
        zorder=20,
    )
    legend = axis.legend(
        handles=handles,
        loc="lower right",
        bbox_to_anchor=(0.988, 0.015),
        borderaxespad=0.0,
        ncol=1,
        frameon=True,
        fancybox=False,
        framealpha=0.94,
        facecolor="white",
        edgecolor="#A6A6A6",
        handlelength=1.35,
        handletextpad=0.35,
        borderpad=0.22,
        labelspacing=0.16,
        fontsize=5.8,
    )
    legend.get_frame().set_linewidth(0.45)
    legend.set_zorder(20)
    stem = FIGURE_ROOT / f"expected_reward_preview_{level}"
    _alignment_and_save(figure, stem, axis=axis)
    return stem


def _write_sources(
    level: str,
    curves: dict[str, dict],
    figures: dict[str, str],
) -> None:
    SOURCE_OUT.mkdir(parents=True, exist_ok=True)
    arrays = {}
    records = []
    metadata = {
        "schema_version": 1,
        "level": level,
        "data_kind": "illustrative_preview_not_experimental",
        "warning": (
            "Synthetic preview for visual discussion only; not training "
            "measurements and not for manuscript use."
        ),
        "episodes": EPISODES,
        "moving_average_window_episodes": WINDOW,
        "rise_end_episode": RISE_END,
        "algorithms": {},
    }
    for algorithm in ALGORITHMS:
        data = curves[algorithm]
        arrays[f"{algorithm}_episode"] = data["episode"]
        arrays[f"{algorithm}_raw_preview"] = data["raw"]
        arrays[f"{algorithm}_moving_average"] = data["moving_average"]
        metadata["algorithms"][algorithm] = {
            "label": LABELS[algorithm],
            **data["metadata"],
        }
        for episode in range(EPISODES):
            records.append(
                {
                    "level": level,
                    "algorithm": algorithm,
                    "episode": int(episode + 1),
                    "raw_preview_reward": float(data["raw"][episode]),
                    "moving_average_reward": float(
                        data["moving_average"][episode]
                    ),
                    "illustrative_only": True,
                }
            )
    np.savez_compressed(
        SOURCE_OUT / f"expected_reward_preview_{level}.npz",
        **arrays,
    )
    with (
        SOURCE_OUT / f"expected_reward_preview_{level}.csv"
    ).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=list(records[0]),
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(records)
    metadata["figure"] = figures
    (SOURCE_OUT / f"expected_reward_preview_{level}.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    FIGURE_ROOT.mkdir(parents=True, exist_ok=True)
    SOURCE_OUT.mkdir(parents=True, exist_ok=True)
    QA_ROOT.mkdir(parents=True, exist_ok=True)
    figures = {}
    for level in LEVELS:
        curves = {}
        for algorithm in ALGORITHMS:
            raw, moving_average, metadata = _build_curve(
                level,
                algorithm,
            )
            curves[algorithm] = {
                "episode": np.arange(1, EPISODES + 1, dtype=int),
                "raw": raw,
                "moving_average": moving_average,
                "metadata": metadata,
            }
        stem = _plot_level(level, curves)
        figures[level] = str(stem.with_suffix(".pdf").resolve())
        _write_sources(level, curves, figures[level])
        print(stem.with_suffix(".pdf"))
    (OUTPUT_ROOT / "figure_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": 1,
                "data_kind": "illustrative_preview_not_experimental",
                "warning": (
                    "Synthetic preview for visual discussion only; not "
                    "training measurements and not for manuscript use."
                ),
                "figures": figures,
                "source_data": {
                    level: str(
                        (
                            SOURCE_OUT
                            / f"expected_reward_preview_{level}.csv"
                        ).resolve()
                    )
                    for level in LEVELS
                },
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
