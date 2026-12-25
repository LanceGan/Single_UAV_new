#!/usr/bin/env python3
"""Plot isolated ICC-style Medium reward curves with a 10-episode average."""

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
    / "icc-reward-curves-short-30ep-icc-kinematics-v4"
)
ALGORITHMS = ("ca_td3", "td3", "d3qn", "ppo")
LABELS = {
    "ca_td3": "CA-TD3",
    "td3": "TD3",
    "d3qn": "D3QN",
    "ppo": "PPO",
}
COLORS = {
    "ca_td3": "#B33A3A",
    "td3": "#2467A8",
    "d3qn": "#31866D",
    "ppo": "#8A5A9E",
}


def _moving_average(values: np.ndarray, window: int) -> np.ndarray:
    if window <= 0 or window > len(values):
        raise ValueError("moving-average window must be in [1, episodes]")
    return np.convolve(
        values,
        np.ones(window, dtype=float) / float(window),
        mode="valid",
    )


def load_series(
    output_root: Path,
    *,
    level: str,
    window: int,
) -> dict[str, dict[str, np.ndarray | str]]:
    series: dict[str, dict[str, np.ndarray | str]] = {}
    for algorithm in ALGORITHMS:
        path = (
            output_root
            / algorithm
            / level
            / "training_history.npz"
        )
        if not path.is_file():
            raise FileNotFoundError(path)
        with np.load(path, allow_pickle=False) as archive:
            rewards = np.asarray(archive["episode_rewards"], dtype=float)
            visited = np.asarray(
                archive["episode_visited_points"],
                dtype=int,
            )
            terminal = np.asarray(archive["episode_terminal"], dtype=bool)
            steps = np.asarray(archive["episode_steps"], dtype=int)
        if rewards.ndim != 1 or rewards.size < window:
            raise ValueError(f"{algorithm} has an invalid reward history")
        episodes = np.arange(1, rewards.size + 1, dtype=int)
        moving_average = _moving_average(rewards, window)
        series[algorithm] = {
            "episode": episodes,
            "reward": rewards,
            "average_episode": episodes[window - 1 :],
            "moving_average": moving_average,
            "visited_points": visited,
            "terminal": terminal,
            "steps": steps,
            "source": str(path.relative_to(ROOT)),
        }
    return series


def write_source(
    output_root: Path,
    series: dict[str, dict],
    *,
    level: str,
    window: int,
) -> None:
    figure_root = output_root / "figures"
    figure_root.mkdir(parents=True, exist_ok=True)
    arrays = {}
    manifest = {}
    for algorithm in ALGORITHMS:
        data = series[algorithm]
        arrays[f"{algorithm}_episode"] = data["episode"]
        arrays[f"{algorithm}_reward"] = data["reward"]
        arrays[f"{algorithm}_average_episode"] = data["average_episode"]
        arrays[f"{algorithm}_moving_average"] = data["moving_average"]
        arrays[f"{algorithm}_visited_points"] = data["visited_points"]
        arrays[f"{algorithm}_terminal"] = data["terminal"]
        arrays[f"{algorithm}_steps"] = data["steps"]
        manifest[algorithm] = {
            "label": LABELS[algorithm],
            "level": level,
            "episodes": int(len(data["reward"])),
            "moving_average_window_episodes": int(window),
            "first_moving_average": float(data["moving_average"][0]),
            "last_moving_average": float(data["moving_average"][-1]),
            "best_episode_reward": float(np.max(data["reward"])),
            "best_episode": int(np.argmax(data["reward"]) + 1),
            "completed_episodes": int(np.sum(data["terminal"])),
            "max_visited_inspection_points": int(
                np.max(data["visited_points"])
            ),
            "source": data["source"],
        }
    np.savez_compressed(
        figure_root / f"icc_reward_{level}_{window}ep_source.npz",
        **arrays,
    )
    (figure_root / f"icc_reward_{level}_{window}ep_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def plot(
    output_root: Path,
    series: dict[str, dict],
    *,
    level: str,
    window: int,
) -> Path:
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
    figure, axis = plt.subplots(1, 1, figsize=(89 / 25.4, 3.05))
    figure.subplots_adjust(
        left=0.165,
        right=0.985,
        bottom=0.185,
        top=0.975,
    )

    handles = []
    all_values = []
    max_episode = 0
    order = ("ca_td3", "d3qn", "td3", "ppo")
    for algorithm in order:
        data = series[algorithm]
        episodes = np.asarray(data["average_episode"], dtype=int)
        moving_average = np.asarray(data["moving_average"], dtype=float)
        all_values.extend(moving_average.tolist())
        max_episode = max(max_episode, int(np.max(data["episode"])))
        axis.plot(
            episodes,
            moving_average,
            color=COLORS[algorithm],
            linewidth=1.2,
            solid_capstyle="round",
            solid_joinstyle="round",
            zorder=3.0,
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

    lower = float(np.min(all_values))
    upper = float(np.max(all_values))
    span = max(upper - lower, 1.0)
    axis.set_xlim(window, max_episode)
    axis.set_ylim(lower - 0.04 * span, upper + 0.20 * span)
    axis.set_xlabel("Training episode", labelpad=2.0)
    axis.set_ylabel("Episode reward", labelpad=3.0)
    axis.tick_params(axis="x", pad=3.0)
    axis.tick_params(axis="y", pad=3.0)
    axis.grid(False)
    legend = axis.legend(
        handles=handles,
        loc="upper left",
        bbox_to_anchor=(0.020, 0.975),
        borderaxespad=0.0,
        ncol=2,
        frameon=True,
        fancybox=False,
        framealpha=0.94,
        facecolor="white",
        edgecolor="#A6A6A6",
        handlelength=1.25,
        handletextpad=0.35,
        columnspacing=0.70,
        borderpad=0.20,
        labelspacing=0.14,
        fontsize=5.7,
    )
    legend.get_frame().set_linewidth(0.5)
    legend.set_zorder(20)

    figure_root = output_root / "figures"
    figure_root.mkdir(parents=True, exist_ok=True)
    stem = figure_root / f"icc_reward_{level}_four_algorithms_{window}ep"
    figure.savefig(
        stem.with_suffix(".pdf"),
        dpi=1200,
        bbox_inches="tight",
        pad_inches=0.015,
    )
    figure.savefig(
        stem.with_suffix(".svg"),
        dpi=1200,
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
    return stem.with_suffix(".pdf")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output_root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
    )
    parser.add_argument(
        "--level",
        choices=("low", "medium", "high"),
        default="medium",
    )
    parser.add_argument("--window", type=int, default=10)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    output_root = args.output_root.resolve()
    series = load_series(
        output_root,
        level=args.level,
        window=int(args.window),
    )
    write_source(
        output_root,
        series,
        level=args.level,
        window=int(args.window),
    )
    print(
        plot(
            output_root,
            series,
            level=args.level,
            window=int(args.window),
        )
    )


if __name__ == "__main__":
    main()
