#!/usr/bin/env python3
"""Plot the completed 12-run v15-ICC E2E reward curves."""

from __future__ import annotations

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
MAC_ROOT = (
    ROOT
    / "journal_results"
    / "v15-icc-formal-3000-v2"
    / "mac"
    / "drm_ho_lookahead_on"
    / "paper_lookahead"
)
WIN2_ROOT = (
    ROOT
    / "sync_bundles"
    / "v15-icc-formal-3000-v2-win2"
)
OUTPUT_ROOT = (
    ROOT
    / "journal_results"
    / "v15-icc-formal-3000-v2"
    / "e2e_reward_curves_v1"
)
FIGURE_ROOT = OUTPUT_ROOT / "figures"
SOURCE_ROOT = OUTPUT_ROOT / "source_data"
QA_ROOT = OUTPUT_ROOT / "qa"
SKILL_SCRIPTS = (
    Path.home() / ".codex" / "skills" / "nature-figure" / "scripts"
)

WINDOW = 5
SYMLOG_LINTHRESH = 100.0
X_LEFT_PAD_EPISODES = 50.0
X_RIGHT_EPISODE = 3000.0
LEVELS = ("low", "medium", "high")
ALGORITHMS = ("drm_ho", "eega_td3", "sa_d3qn", "capud_ppo")
LABELS = {
    "drm_ho": "DRM-HO",
    "eega_td3": "EEGA-TD3",
    "sa_d3qn": "SA-D3QN",
    "capud_ppo": "CAPUD-PPO",
}
COLORS = {
    "drm_ho": "#B33A3A",
    "eega_td3": "#2467A8",
    "sa_d3qn": "#31866D",
    "capud_ppo": "#8A5A9E",
}


def _history_path(algorithm: str, level: str) -> Path:
    if algorithm == "drm_ho":
        return (
            MAC_ROOT
            / level
            / "td3_bc"
            / "training_history.npz"
        )
    return (
        WIN2_ROOT
        / algorithm
        / level
        / "training_history.npz"
    )


def _eval_path(algorithm: str, level: str) -> Path:
    return _history_path(algorithm, level).with_name("eval_history.json")


def _load_series(level: str) -> dict[str, dict]:
    result = {}
    for algorithm in ALGORITHMS:
        path = _history_path(algorithm, level)
        if not path.is_file():
            raise FileNotFoundError(path)
        with np.load(path, allow_pickle=False) as archive:
            rewards = np.asarray(
                archive["episode_rewards"], dtype=float
            )
        if rewards.shape != (3000,) or not np.all(np.isfinite(rewards)):
            raise ValueError(
                f"{algorithm}/{level}: expected 3000 finite rewards, "
                f"got {rewards.shape}"
            )
        episodes = np.arange(1, rewards.size + 1, dtype=int)
        # Trailing moving average with partial windows at the start.  This
        # keeps the episode-1 value visible as the first plotted point while
        # using the requested 5-episode average thereafter.
        trailing = np.empty_like(rewards, dtype=float)
        running_sum = 0.0
        for index, value in enumerate(rewards):
            running_sum += value
            if index >= WINDOW:
                running_sum -= rewards[index - WINDOW]
            trailing[index] = running_sum / min(index + 1, WINDOW)
        eval_path = _eval_path(algorithm, level)
        eval_payload = (
            json.loads(eval_path.read_text(encoding="utf-8"))
            if eval_path.is_file()
            else {}
        )
        best = (
            eval_payload.get("eval_best")
            or eval_payload.get("best")
            or {}
        )
        result[algorithm] = {
            "episode": episodes,
            "reward": rewards,
            "average_episode": episodes,
            "moving_average": trailing,
            "source": str(path.resolve()),
            "eval_best": {
                key: best.get(key)
                for key in (
                    "episode",
                    "mission_complete",
                    "qos_feasible",
                    "visited_inspection_points",
                    "uploaded_mb",
                    "task_time_s",
                    "transmission_delay_s",
                    "outage_time_s",
                )
            },
        }
    return result


def _write_sources(level: str, series: dict[str, dict]) -> None:
    SOURCE_ROOT.mkdir(parents=True, exist_ok=True)
    arrays = {}
    manifest = {
        "level": level,
        "episodes": 3000,
        "moving_average_window_episodes": WINDOW,
        "moving_average_definition": (
            "trailing unweighted mean of the current and preceding up to "
            "4 episode rewards; the first point is the raw episode-1 reward"
        ),
        "algorithms": {},
    }
    for algorithm in ALGORITHMS:
        data = series[algorithm]
        arrays[f"{algorithm}_episode"] = data["episode"]
        arrays[f"{algorithm}_episode_reward"] = data["reward"]
        arrays[f"{algorithm}_average_episode"] = data["average_episode"]
        arrays[f"{algorithm}_reward_5ep"] = data["moving_average"]
        manifest["algorithms"][algorithm] = {
            "label": LABELS[algorithm],
            "source": data["source"],
            "episodes": int(len(data["reward"])),
            "first_episode_reward": float(data["reward"][0]),
            "episode_one_is_raw_reward": True,
            "first_half_mean": float(np.mean(data["reward"][:1500])),
            "second_half_mean": float(np.mean(data["reward"][1500:])),
            "last_10ep_moving_average": float(
                data["moving_average"][-1]
            ),
            "eval_best": data["eval_best"],
        }
    np.savez_compressed(
        SOURCE_ROOT / f"v15_icc_e2e_reward_{level}.npz",
        **arrays,
    )
    (SOURCE_ROOT / f"v15_icc_e2e_reward_{level}.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _style() -> None:
    mpl.rcParams.update(
        {
            "font.family": ["Times New Roman", "Times", "DejaVu Serif"],
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.size": 7.0,
            "axes.labelsize": 6.7,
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


def _align_and_save(
    figure,
    stem: Path,
    *,
    axes,
    panel_ids,
) -> None:
    sys.path.insert(0, str(SKILL_SCRIPTS))
    from audit_panel_alignment import require_matplotlib_panel_alignment

    QA_ROOT.mkdir(parents=True, exist_ok=True)
    qa_stem = QA_ROOT / stem.name
    require_matplotlib_panel_alignment(
        figure,
        axes=list(axes),
        panel_ids=list(panel_ids),
        json_out=qa_stem.with_suffix(".alignment.json"),
        overlay_svg=qa_stem.with_suffix(".alignment.svg"),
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


def _shared(
    level: str,
    series: dict[str, dict],
) -> Path:
    _style()
    figure, axis = plt.subplots(1, 1, figsize=(3.50, 2.78))
    # Reserve a compact in-figure legend band so the legend stays inside the
    # exported figure without covering any reward curve.
    figure.subplots_adjust(left=0.175, right=0.985, bottom=0.18, top=0.86)
    handles = []
    for algorithm in ALGORITHMS:
        data = series[algorithm]
        axis.plot(
            data["average_episode"],
            data["moving_average"],
            color=COLORS[algorithm],
            linewidth=1.15,
            marker="o",
            markersize=2.2,
            markeredgewidth=0.0,
            markevery=[0],
            clip_on=False,
            solid_capstyle="round",
            solid_joinstyle="round",
        )
        handles.append(
            Line2D(
                [],
                [],
                color=COLORS[algorithm],
                linewidth=1.15,
                marker="o",
                markersize=2.2,
                markeredgewidth=0.0,
                label=LABELS[algorithm],
            )
        )
    axis.set_yscale(
        "symlog",
        linthresh=SYMLOG_LINTHRESH,
        linscale=0.6,
        base=10,
    )
    axis.yaxis.set_major_formatter(ScalarFormatter(useOffset=False))
    axis.set_xlim(-X_LEFT_PAD_EPISODES, X_RIGHT_EPISODE)
    axis.set_xticks([0, 500, 1000, 1500, 2000, 2500, 3000])
    axis.set_xlabel("Training episode", labelpad=2.0)
    axis.set_ylabel("Episode reward", labelpad=3.0)
    axis.grid(False)
    legend = figure.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.58, 0.985),
        borderaxespad=0.0,
        ncol=2,
        frameon=True,
        fancybox=False,
        framealpha=0.95,
        facecolor="white",
        edgecolor="#A6A6A6",
        handlelength=1.25,
        handletextpad=0.35,
        columnspacing=0.70,
        borderpad=0.20,
        fontsize=5.6,
    )
    legend.get_frame().set_linewidth(0.5)
    stem = FIGURE_ROOT / f"e5_reward_vs_episode_{level}"
    _align_and_save(figure, stem, axes=[axis], panel_ids=["a"])
    return stem


def _small_multiples(
    level: str,
    series: dict[str, dict],
) -> Path:
    _style()
    figure, axes = plt.subplots(
        2,
        2,
        sharex=True,
        figsize=(7.20, 4.25),
    )
    figure.subplots_adjust(
        left=0.095,
        right=0.985,
        bottom=0.15,
        top=0.94,
        hspace=0.40,
        wspace=0.27,
    )
    for index, (axis, algorithm) in enumerate(
        zip(axes.flat, ALGORITHMS)
    ):
        data = series[algorithm]
        axis.plot(
            data["average_episode"],
            data["moving_average"],
            color=COLORS[algorithm],
            linewidth=1.10,
            marker="o",
            markersize=2.0,
            markeredgewidth=0.0,
            markevery=[0],
            clip_on=False,
            solid_capstyle="round",
            solid_joinstyle="round",
            rasterized=True,
        )
        if algorithm == "eega_td3":
            axis.set_yscale(
                "symlog",
                linthresh=SYMLOG_LINTHRESH,
                linscale=0.6,
                base=10,
            )
            axis.yaxis.set_major_formatter(
                ScalarFormatter(useOffset=False)
            )
        axis.set_xlim(-X_LEFT_PAD_EPISODES, X_RIGHT_EPISODE)
        axis.set_xticks([0, 1000, 2000, 3000])
        axis.grid(False)
        axis.text(
            0.0,
            1.035,
            f"({chr(97 + index)}) {LABELS[algorithm]}",
            transform=axis.transAxes,
            ha="left",
            va="bottom",
            fontsize=6.0,
            fontweight="bold",
            color=COLORS[algorithm],
        )
        if index >= 2:
            axis.set_xlabel("Training episode", labelpad=2.0)
        if index % 2 == 0:
            axis.set_ylabel("Episode reward", labelpad=2.5)
    stem = (
        FIGURE_ROOT
        / f"e5_reward_vs_episode_small_multiples_{level}"
    )
    _align_and_save(
        figure,
        stem,
        axes=list(axes.flat),
        panel_ids=list("abcd"),
    )
    return stem


def main() -> None:
    FIGURE_ROOT.mkdir(parents=True, exist_ok=True)
    SOURCE_ROOT.mkdir(parents=True, exist_ok=True)
    QA_ROOT.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema_version": 1,
        "protocol": "v15-icc-positive-progress-kinematics-v1",
        "algorithms": list(ALGORITHMS),
        "window_episodes": WINDOW,
        "levels": {},
    }
    for level in LEVELS:
        series = _load_series(level)
        _write_sources(level, series)
        shared = _shared(level, series)
        small = _small_multiples(level, series)
        manifest["levels"][level] = {
            "shared": str(shared.resolve()),
            "small_multiples": str(small.resolve()),
            "source_data": str(
                (
                    SOURCE_ROOT
                    / f"v15_icc_e2e_reward_{level}.npz"
                ).resolve()
            ),
        }
        print(shared.with_suffix(".pdf"))
        print(small.with_suffix(".pdf"))
    (OUTPUT_ROOT / "figure_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
