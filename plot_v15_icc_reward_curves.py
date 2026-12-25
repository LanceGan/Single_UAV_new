#!/usr/bin/env python3
"""Plot the isolated V15-algorithm ICC-progress reward curves."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT_ROOT = (
    ROOT
    / "journal_results"
    / "v15-icc-progress-short30-unified-reward-v2"
)
WINDOW = 10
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


def history_path(root: Path, algorithm: str, level: str) -> Path:
    return {
        "drm_ho": root
        / "drm_ho"
        / "paper_lookahead"
        / level
        / "td3_bc",
        "eega_td3": root / "eega_td3" / "baseline" / level / "td3",
        "sa_d3qn": root / "sa_d3qn" / level / "d3qn",
        "capud_ppo": root / "capud_ppo" / "baseline" / level / "ppo",
    }[algorithm] / "training_history.npz"


def eval_path(root: Path, algorithm: str, level: str) -> Path:
    return history_path(root, algorithm, level).with_name(
        "eval_history.json"
    )


def load_series(root: Path, level: str) -> dict[str, dict]:
    series = {}
    for algorithm in ALGORITHMS:
        path = history_path(root, algorithm, level)
        with np.load(path, allow_pickle=False) as archive:
            rewards = np.asarray(archive["episode_rewards"], dtype=float)
            guided = (
                np.asarray(archive["episode_guided"], dtype=bool)
                if "episode_guided" in archive.files
                else np.zeros(len(rewards), dtype=bool)
            )
        if rewards.size < WINDOW:
            raise ValueError(f"{algorithm} has fewer than {WINDOW} episodes")
        episodes = np.arange(1, rewards.size + 1, dtype=int)
        moving_average = np.convolve(
            rewards,
            np.ones(WINDOW, dtype=float) / WINDOW,
            mode="valid",
        )
        item = {
            "episode": episodes,
            "reward": rewards,
            "average_episode": episodes[WINDOW - 1 :],
            "moving_average": moving_average,
            "guided_any": bool(np.any(guided)),
            "source": str(path.relative_to(ROOT)),
        }
        epath = eval_path(root, algorithm, level)
        if epath.is_file():
            payload = json.loads(epath.read_text(encoding="utf-8"))
            best = payload.get("eval_best", payload.get("best", {}))
            item["eval_best"] = {
                key: best.get(key)
                for key in (
                    "episode",
                    "success",
                    "mission_complete",
                    "qos_feasible",
                    "visited_inspection_points",
                    "uploaded_mb",
                    "task_time_s",
                    "transmission_delay_s",
                    "outage_time_s",
                    "mean_upload_rate_mb_s",
                )
            }
        series[algorithm] = item
    return series


def write_manifest(root: Path, series: dict[str, dict], level: str) -> None:
    figure_root = root / "figures"
    figure_root.mkdir(parents=True, exist_ok=True)
    manifest = {
        "level": level,
        "moving_average_window_episodes": WINDOW,
        "algorithms": {},
    }
    arrays = {}
    for algorithm in ALGORITHMS:
        data = series[algorithm]
        arrays[f"{algorithm}_episode"] = data["episode"]
        arrays[f"{algorithm}_reward"] = data["reward"]
        arrays[f"{algorithm}_average_episode"] = data["average_episode"]
        arrays[f"{algorithm}_moving_average"] = data["moving_average"]
        manifest["algorithms"][algorithm] = {
            "label": LABELS[algorithm],
            "episodes": int(len(data["reward"])),
            "guided_any": data["guided_any"],
            "first_moving_average": float(data["moving_average"][0]),
            "last_moving_average": float(data["moving_average"][-1]),
            "best_episode_reward": float(np.max(data["reward"])),
            "best_episode": int(np.argmax(data["reward"]) + 1),
            "source": data["source"],
            "eval_best": data.get("eval_best"),
        }
    np.savez_compressed(
        figure_root / f"v15_icc_reward_{level}_10ep_source.npz",
        **arrays,
    )
    (figure_root / f"v15_icc_reward_{level}_10ep_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def _style() -> None:
    mpl.rcParams.update(
        {
            "font.family": ["Times New Roman", "Times", "DejaVu Serif"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.size": 7.0,
            "axes.labelsize": 6.7,
            "xtick.labelsize": 5.9,
            "ytick.labelsize": 5.9,
            "axes.spines.right": True,
            "axes.spines.top": True,
            "axes.linewidth": 0.65,
            "xtick.direction": "in",
            "ytick.direction": "in",
            "xtick.major.width": 0.55,
            "ytick.major.width": 0.55,
        }
    )


def _save(figure, root: Path, stem: str, level: str) -> Path:
    target = root / "figures" / f"{stem}_{level}"
    target.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(
        target.with_suffix(".pdf"),
        dpi=1200,
        bbox_inches="tight",
        pad_inches=0.015,
    )
    figure.savefig(
        target.with_suffix(".svg"),
        dpi=1200,
        bbox_inches="tight",
        pad_inches=0.015,
    )
    figure.savefig(
        target.with_suffix(".png"),
        dpi=600,
        bbox_inches="tight",
        pad_inches=0.015,
    )
    figure.savefig(
        target.with_suffix(".tiff"),
        dpi=600,
        bbox_inches="tight",
        pad_inches=0.015,
        pil_kwargs={"compression": "tiff_lzw"},
    )
    plt.close(figure)
    return target.with_suffix(".pdf")


def plot_shared(
    root: Path,
    series: dict[str, dict],
    level: str,
) -> Path:
    _style()
    figure, axis = plt.subplots(1, 1, figsize=(89 / 25.4, 3.05))
    figure.subplots_adjust(left=0.18, right=0.985, bottom=0.19, top=0.975)
    handles = []
    for algorithm in ALGORITHMS:
        data = series[algorithm]
        x = np.asarray(data["average_episode"], dtype=int)
        y = np.asarray(data["moving_average"], dtype=float)
        axis.plot(
            x,
            y,
            color=COLORS[algorithm],
            linewidth=1.2,
            solid_capstyle="round",
            solid_joinstyle="round",
        )
        handles.append(
            Line2D(
                [],
                [],
                color=COLORS[algorithm],
                linewidth=1.2,
                label=LABELS[algorithm],
            )
        )
    episodes = len(next(iter(series.values()))["reward"])
    axis.set_yscale("symlog", linthresh=100.0, linscale=0.6)
    axis.set_xlim(WINDOW, episodes)
    axis.set_xlabel("Training episode", labelpad=2.0)
    axis.set_ylabel("Episode reward", labelpad=3.0)
    axis.grid(False)
    legend = axis.legend(
        handles=handles,
        loc="upper right",
        bbox_to_anchor=(0.985, 0.975),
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
    return _save(
        figure,
        root,
        "v15_icc_reward_four_algorithms_10ep_shared_symlog",
        level,
    )


def plot_small_multiples(
    root: Path,
    series: dict[str, dict],
    level: str,
) -> Path:
    _style()
    figure, axes = plt.subplots(
        2,
        2,
        sharex=True,
        figsize=(183 / 25.4, 4.35),
    )
    figure.subplots_adjust(
        left=0.085,
        right=0.985,
        bottom=0.145,
        top=0.975,
        hspace=0.28,
        wspace=0.24,
    )
    episodes = len(next(iter(series.values()))["reward"])
    for index, (axis, algorithm) in enumerate(zip(axes.flat, ALGORITHMS)):
        data = series[algorithm]
        axis.plot(
            data["episode"],
            data["reward"],
            color=COLORS[algorithm],
            linewidth=0.36,
            alpha=0.13,
            rasterized=True,
        )
        axis.plot(
            data["average_episode"],
            data["moving_average"],
            color=COLORS[algorithm],
            linewidth=1.08,
            solid_capstyle="round",
            solid_joinstyle="round",
            rasterized=True,
        )
        axis.set_xlim(WINDOW, episodes)
        axis.grid(False)
        axis.text(
            0.045,
            0.950,
            f"({chr(97 + index)}) {LABELS[algorithm]}",
            transform=axis.transAxes,
            ha="left",
            va="top",
            fontsize=6.0,
            fontweight="bold",
            color=COLORS[algorithm],
        )
        if index >= 2:
            axis.set_xlabel("Training episode", labelpad=2.0)
        if index % 2 == 0:
            axis.set_ylabel("Episode reward", labelpad=2.5)
    return _save(
        figure,
        root,
        "v15_icc_reward_four_algorithms_10ep_small_multiples",
        level,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output_root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--level", choices=("low", "medium", "high"), default="medium")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    root = args.output_root.resolve()
    series = load_series(root, args.level)
    write_manifest(root, series, args.level)
    print(plot_shared(root, series, args.level))
    print(plot_small_multiples(root, series, args.level))


if __name__ == "__main__":
    main()
