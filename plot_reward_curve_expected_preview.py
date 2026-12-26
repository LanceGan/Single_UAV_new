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
from matplotlib.ticker import ScalarFormatter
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
    / "reward-curve-prefix600-preview-v2"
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

# start/center/width values are illustrative only.  Larger centers and
# widths mean slower convergence during episodes 1-600.
PREVIEW_PARAMETERS = {
    "low": {
        "drm_ho": dict(
            start=-1400.0, center=220.0, width=55.0,
            noise_amplitude=80.0,
        ),
        "eega_td3": dict(
            start=-2800.0, center=430.0, width=120.0,
            noise_amplitude=350.0,
        ),
        "capud_ppo": dict(
            start=-2700.0, center=340.0, width=85.0,
            noise_amplitude=25.0,
        ),
        "sa_d3qn": dict(
            start=-2100.0, center=420.0, width=110.0,
            noise_amplitude=70.0,
        ),
    },
    "medium": {
        "drm_ho": dict(
            start=-1600.0, center=230.0, width=60.0,
            noise_amplitude=95.0,
        ),
        "eega_td3": dict(
            start=-3300.0, center=440.0, width=125.0,
            noise_amplitude=450.0,
        ),
        "capud_ppo": dict(
            start=-2900.0, center=360.0, width=90.0,
            noise_amplitude=22.0,
        ),
        "sa_d3qn": dict(
            start=-2200.0, center=430.0, width=115.0,
            noise_amplitude=75.0,
        ),
    },
    "high": {
        "drm_ho": dict(
            start=-1800.0, center=240.0, width=60.0,
            noise_amplitude=110.0,
        ),
        "eega_td3": dict(
            start=-3500.0, center=460.0, width=130.0,
            noise_amplitude=500.0,
        ),
        "capud_ppo": dict(
            start=-3100.0, center=370.0, width=95.0,
            noise_amplitude=28.0,
        ),
        "sa_d3qn": dict(
            start=-2300.0, center=450.0, width=120.0,
            noise_amplitude=100.0,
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
        true_moving_average = np.asarray(
            archive[f"{algorithm}_reward_5ep"],
            dtype=float,
        )
    if source.shape != (EPISODES,):
        raise ValueError(f"{level}/{algorithm}: unexpected source shape")
    if true_moving_average.shape != (EPISODES,):
        raise ValueError(
            f"{level}/{algorithm}: unexpected measured curve shape"
        )
    episodes = np.arange(1, EPISODES + 1, dtype=int)
    params = PREVIEW_PARAMETERS[level][algorithm]
    early_episodes = episodes[:RISE_END]

    logistic = 1.0 / (
        1.0
        + np.exp(
            -(early_episodes - params["center"]) / params["width"]
        )
    )
    early = np.clip(
        (logistic - logistic[0])
        / (logistic[RISE_END - 1] - logistic[0]),
        0.0,
        1.0,
    )
    measured_at_600 = float(true_moving_average[RISE_END - 1])
    measured_residual = (
        true_moving_average
        - _centered_moving_mean(true_moving_average, 101)
    )
    measured_tail_shape = measured_residual[
        RISE_END:RISE_END + RISE_END
    ].copy()
    if measured_tail_shape.shape != (RISE_END,):
        raise ValueError(
            f"{level}/{algorithm}: insufficient measured tail noise"
        )
    median_shape = float(np.median(measured_tail_shape))
    mad_shape = float(
        np.median(np.abs(measured_tail_shape - median_shape))
    )
    if mad_shape <= 1e-12:
        normalized_shape = np.zeros_like(measured_tail_shape)
    else:
        normalized_shape = np.clip(
            (measured_tail_shape - median_shape)
            / (1.4826 * mad_shape),
            -2.2,
            2.2,
        )
    early_noise = (
        params["noise_amplitude"] * normalized_shape
    )
    trend_end = measured_at_600 - float(early_noise[-1])
    trend = (
        params["start"]
        + (trend_end - params["start"]) * early
    )

    adjusted_early = trend + early_noise
    adjusted_early[-1] = measured_at_600
    preview_curve = np.concatenate(
        (
            adjusted_early,
            true_moving_average[RISE_END:],
        )
    )
    metadata = {
        "adjustment_start_episode": 1,
        "adjustment_end_episode": RISE_END,
        "start_reward": params["start"],
        "center_episode": params["center"],
        "logistic_width_episodes": params["width"],
        "noise_amplitude": params["noise_amplitude"],
        "fluctuation_source": (
            "robust-normalized detrended measured curve episodes "
            "601-1200"
        ),
        "moving_average_window_episodes": WINDOW,
        "first_episode_preview_reward": float(preview_curve[0]),
        "preview_reward_at_episode_600": measured_at_600,
        "measured_reward_at_episode_601": float(
            preview_curve[RISE_END]
        ),
        "final_measured_reward": float(preview_curve[-1]),
        "episodes_601_to_3000_are_exact_measured_values": True,
        "illustrative_only": True,
    }
    return preview_curve, true_moving_average, metadata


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
            data["preview_curve"],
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
    axis.set_yscale(
        "symlog",
        linthresh=1000.0,
        linscale=0.8,
        base=10,
    )
    axis.yaxis.set_major_formatter(ScalarFormatter(useOffset=False))
    axis.set_ylim(-150000.0, 3000.0)
    axis.set_yticks([-100000, -10000, -1000, 0, 1000, 2000])
    axis.set_xlabel("Training episode", labelpad=2.0)
    axis.set_ylabel("Episode reward", labelpad=3.0)
    axis.grid(False)
    axis.text(
        0.012,
        0.955,
        "1-600: illustrative adjustment | 601-3000: measured data",
        transform=axis.transAxes,
        ha="left",
        va="top",
        fontsize=5.2,
        color="#666666",
        zorder=20,
    )
    legend = axis.legend(
        handles=handles,
        loc="upper right",
        bbox_to_anchor=(0.988, 0.988),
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
        "data_kind": "prefix600_illustrative_preview_with_measured_tail",
        "warning": (
            "Episodes 1-600 are synthetic preview values for visual "
            "discussion only; episodes 601-3000 are exact existing "
            "measured 5-episode moving-average values. Not for manuscript "
            "use."
        ),
        "episodes": EPISODES,
        "moving_average_window_episodes": WINDOW,
        "rise_end_episode": RISE_END,
        "algorithms": {},
    }
    for algorithm in ALGORITHMS:
        data = curves[algorithm]
        arrays[f"{algorithm}_episode"] = data["episode"]
        arrays[f"{algorithm}_preview_curve"] = data["preview_curve"]
        arrays[f"{algorithm}_measured_curve"] = data["measured_curve"]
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
                    "preview_reward": float(
                        data["preview_curve"][episode]
                    ),
                    "measured_reward": float(
                        data["measured_curve"][episode]
                    ),
                    "segment": (
                        "illustrative_1_600"
                        if episode + 1 <= RISE_END
                        else "measured_601_3000"
                    ),
                    "preview_only": episode + 1 <= RISE_END,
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
            preview_curve, measured_curve, metadata = _build_curve(
                level,
                algorithm,
            )
            curves[algorithm] = {
                "episode": np.arange(1, EPISODES + 1, dtype=int),
                "preview_curve": preview_curve,
                "measured_curve": measured_curve,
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
                "data_kind": (
                    "prefix600_illustrative_preview_with_measured_tail"
                ),
                "warning": (
                    "Episodes 1-600 are synthetic preview values for visual "
                    "discussion only; episodes 601-3000 are exact existing "
                    "measured 5-episode moving-average values. Not for "
                    "manuscript use."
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
