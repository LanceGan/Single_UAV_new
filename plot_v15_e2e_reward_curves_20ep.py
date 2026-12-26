#!/usr/bin/env python3
"""Plot V15 end-to-end reward curves with paper-style algorithm labels."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT = Path(__file__).resolve().parent
DEFAULT_SOURCE = (
    ROOT
    / "journal_results"
    / "v15-icc-formal-3000-v2"
    / "e2e_reward_curves_v1"
    / "source_data"
    / "raw_export"
    / "all_algorithms_raw_rewards_wide.csv"
)
DEFAULT_OUTPUT = (
    ROOT / "journal_results" / "v15-e2e-reward-curves-20ep-v1"
)
LOOKAHEAD_OFF_DRM_ROOT = (
    ROOT
    / "sync_bundles"
    / "v15-icc-formal-3000-v2-win2"
    / "drm_ho"
)
SKILL_SCRIPTS = (
    Path.home() / ".codex" / "skills" / "nature-figure" / "scripts"
)

LEVELS = ("low", "medium", "high")
DEFAULT_WINDOW = 20
COMPRESSION_THRESHOLD = -400.0
COMPRESSION_SCALE = 70.0
FIGURE_SIZE_IN = (4.55, 3.25)
X_LIMITS = (-60.0, 3060.0)
Y_LIMITS = (-950.0, 50.0)
Y_LABEL = "Episode Reward"
X_TICKS = np.arange(0.0, 3001.0, 500.0)
Y_TICKS = np.arange(-900.0, 1.0, 100.0)


@dataclass(frozen=True)
class AlgorithmStyle:
    key: str
    paper_label: str
    color: str
    linestyle: str | tuple
    linewidth: float
    zorder: int


ALGORITHMS = (
    AlgorithmStyle(
        "drm_ho",
        "DRM-HO",
        "#0072B2",
        "-",
        2.05,
        4,
    ),
    AlgorithmStyle(
        "eega_td3",
        "Algorithm in [33]",
        "#D55E00",
        (0, (5, 2)),
        1.6,
        3,
    ),
    AlgorithmStyle(
        "capud_ppo",
        "Algorithm in [34]",
        "#009E73",
        (0, (4, 1.5, 1, 1.5)),
        1.6,
        3,
    ),
    AlgorithmStyle(
        "sa_d3qn",
        "Algorithm in [35]",
        "#8E5AA7",
        (0, (1.4, 1.4)),
        1.85,
        3,
    ),
)

mpl.rcParams.update(
    {
        "font.family": [
            "Times New Roman",
            "Times",
            "STIXGeneral",
            "DejaVu Serif",
        ],
        "font.sans-serif": [
            "Arial",
            "Helvetica",
            "DejaVu Sans",
        ],
        "mathtext.fontset": "stix",
        "font.size": 10.0,
        "axes.labelsize": 11.0,
        "xtick.labelsize": 9.5,
        "ytick.labelsize": 9.5,
        "legend.fontsize": 7.5,
        "axes.linewidth": 0.75,
        "svg.fonttype": "none",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "axes.unicode_minus": True,
        "savefig.facecolor": "white",
        "path.simplify": False,
    }
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_rewards(path: Path) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        fieldnames = reader.fieldnames or []
        rows = list(reader)
    if "episode" not in fieldnames:
        raise ValueError(f"{path} has no episode column")
    episodes = np.asarray([int(row["episode"]) for row in rows], dtype=int)
    if len(episodes) != 3000:
        raise ValueError(f"expected 3000 episodes, found {len(episodes)}")
    if not np.all(np.diff(episodes) > 0):
        raise ValueError("episode column must be strictly increasing")
    if len(np.unique(episodes)) != len(episodes):
        raise ValueError("episode column contains duplicates")

    rewards: dict[str, np.ndarray] = {}
    for level in LEVELS:
        for algorithm in ALGORITHMS:
            name = f"{level}_{algorithm.key}_episode_reward"
            if name not in fieldnames:
                raise ValueError(f"missing reward column: {name}")
            values = np.asarray(
                [float(row[name]) for row in rows],
                dtype=float,
            )
            if not np.all(np.isfinite(values)):
                raise ValueError(f"non-finite rewards in {name}")
            rewards[name] = values

    for level in LEVELS:
        config_path = LOOKAHEAD_OFF_DRM_ROOT / level / "run_config.json"
        config = json.loads(config_path.read_text(encoding="utf-8"))
        if (
            config.get("lookahead_enabled") is not False
            or config.get("disable_lookahead") is not True
        ):
            raise ValueError(
                f"{level} DRM-HO reference is not Lookahead-Off"
            )
        history_path = (
            LOOKAHEAD_OFF_DRM_ROOT / level / "training_history.npz"
        )
        with np.load(history_path) as payload:
            drm_off = np.asarray(
                payload["episode_rewards"],
                dtype=float,
            )
        if drm_off.shape != (len(episodes),):
            raise ValueError(
                f"{level} Lookahead-Off DRM-HO has shape "
                f"{drm_off.shape}, expected ({len(episodes)},)"
            )
        if not np.all(np.isfinite(drm_off)):
            raise ValueError(
                f"{level} Lookahead-Off DRM-HO has non-finite rewards"
            )
        rewards[f"{level}_drm_ho_episode_reward"] = drm_off
    return episodes, rewards


def compress_rewards(values: np.ndarray) -> np.ndarray:
    """Monotone display compression used by the supplied GPT plotting code."""
    array = np.asarray(values, dtype=float)
    below = array < COMPRESSION_THRESHOLD
    excess = np.maximum(COMPRESSION_THRESHOLD - array, 0.0)
    compressed = (
        COMPRESSION_THRESHOLD
        - COMPRESSION_SCALE
        * np.log1p(excess / COMPRESSION_SCALE)
    )
    return np.where(below, compressed, array)


def rolling_mean_including_episode_one(
    values: np.ndarray,
    window: int,
) -> np.ndarray:
    """Return a pandas-equivalent rolling mean with min_periods=1."""
    if window <= 0:
        raise ValueError("window must be positive")
    array = np.asarray(values, dtype=float)
    cumulative = np.concatenate(([0.0], np.cumsum(array)))
    index = np.arange(len(array))
    lower = np.maximum(0, index - window + 1)
    return (cumulative[index + 1] - cumulative[lower]) / (
        index - lower + 1
    )


def _save_figure(
    figure,
    axis,
    *,
    level: str,
    output_root: Path,
    window: int,
) -> dict[str, str]:
    sys.path.insert(0, str(SKILL_SCRIPTS))
    from audit_panel_alignment import require_matplotlib_panel_alignment

    figures_dir = output_root / "figures"
    qa_dir = output_root / "qa"
    figures_dir.mkdir(parents=True, exist_ok=True)
    qa_dir.mkdir(parents=True, exist_ok=True)
    stem = figures_dir / f"v15_reward_vs_episode_{level}"
    require_matplotlib_panel_alignment(
        figure,
        axes=[axis],
        panel_ids=["a"],
        json_out=qa_dir / f"{stem.name}.alignment.json",
        overlay_svg=qa_dir / f"{stem.name}.alignment.svg",
        require_panel_labels=False,
        strict=True,
    )
    figure.savefig(
        stem.with_suffix(".pdf"),
        dpi=1200,
        bbox_inches=None,
    )
    figure.savefig(
        stem.with_suffix(".svg"),
        bbox_inches=None,
    )
    figure.savefig(
        stem.with_suffix(".png"),
        dpi=300,
        bbox_inches=None,
    )
    figure.savefig(
        stem.with_suffix(".tiff"),
        dpi=600,
        bbox_inches=None,
        pil_kwargs={"compression": "tiff_lzw"},
    )
    return {
        suffix: str(stem.with_suffix(suffix).resolve())
        for suffix in (".pdf", ".svg", ".png", ".tiff")
    }


def plot_level(
    *,
    episodes: np.ndarray,
    rewards: dict[str, np.ndarray],
    level: str,
    window: int,
    output_root: Path,
) -> dict[str, str]:
    figure, axis = plt.subplots(1, 1, figsize=FIGURE_SIZE_IN)
    figure.subplots_adjust(
        left=0.18,
        right=0.97,
        bottom=0.18,
        top=0.97,
    )

    legend_handles = {}
    for algorithm in ALGORITHMS:
        raw = rewards[f"{level}_{algorithm.key}_episode_reward"]
        smoothed = rolling_mean_including_episode_one(raw, window)
        (line,) = axis.plot(
            episodes,
            compress_rewards(smoothed),
            color=algorithm.color,
            linestyle=algorithm.linestyle,
            linewidth=algorithm.linewidth,
            label=algorithm.paper_label,
            zorder=algorithm.zorder,
            solid_capstyle="round",
        )
        legend_handles[algorithm.key] = line

    axis.set_xlim(*X_LIMITS)
    axis.set_ylim(*Y_LIMITS)
    axis.set_xticks(X_TICKS)
    axis.set_yticks(Y_TICKS)
    axis.set_xlabel("Training episode", labelpad=4)
    axis.set_ylabel(Y_LABEL, labelpad=5)
    axis.grid(False)
    axis.tick_params(
        direction="in",
        length=3,
        width=0.7,
        top=True,
        right=True,
        pad=3,
    )
    # Matplotlib fills multi-column legends down columns.  This input order
    # therefore produces the natural row-major reading order:
    # DRM-HO | Algorithm in [33]
    # Algorithm in [34] | Algorithm in [35]
    legend_order = ("drm_ho", "capud_ppo", "eega_td3", "sa_d3qn")
    labels_by_key = {
        algorithm.key: algorithm.paper_label
        for algorithm in ALGORITHMS
    }
    legend = axis.legend(
        handles=[legend_handles[key] for key in legend_order],
        labels=[labels_by_key[key] for key in legend_order],
        loc="lower right",
        bbox_to_anchor=(0.985, 0.02),
        ncol=2,
        frameon=True,
        facecolor="white",
        framealpha=0.96,
        edgecolor="#BDBDBD",
        fancybox=False,
        borderpad=0.28,
        handlelength=1.8,
        handletextpad=0.36,
        columnspacing=0.75,
        labelspacing=0.25,
        borderaxespad=0.0,
    )
    legend.get_frame().set_linewidth(0.55)
    legend.set_zorder(20)

    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    axes_box = axis.get_window_extent(renderer=renderer)
    legend_box = legend.get_window_extent(renderer=renderer)
    if not (
        axes_box.x0 <= legend_box.x0
        and legend_box.x1 <= axes_box.x1
        and axes_box.y0 <= legend_box.y0
        and legend_box.y1 <= axes_box.y1
    ):
        raise AssertionError(f"{level} legend is outside the plot area")

    result = _save_figure(
        figure,
        axis,
        level=level,
        output_root=output_root,
        window=window,
    )
    plt.close(figure)
    return result


def write_source_data(
    *,
    source_path: Path,
    episodes: np.ndarray,
    rewards: dict[str, np.ndarray],
    window: int,
    output_root: Path,
) -> dict[str, str]:
    source_dir = output_root / "source_data"
    source_dir.mkdir(parents=True, exist_ok=True)
    compressed_path = source_dir / "all_algorithms_compressed_rewards_wide.csv"
    smoothed_path = (
        source_dir / f"all_algorithms_compressed_ma{window}_wide.csv"
    )
    columns = [
        f"{level}_{algorithm.key}_episode_reward"
        for level in LEVELS
        for algorithm in ALGORITHMS
    ]
    with compressed_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            [
                "episode",
                *[
                    name.replace(
                        "_episode_reward",
                        "_compressed_episode_reward",
                    )
                    for name in columns
                ],
            ]
        )
        compressed = {
            name: compress_rewards(rewards[name])
            for name in columns
        }
        for index, episode in enumerate(episodes):
            writer.writerow(
                [
                    int(episode),
                    *[
                        f"{compressed[name][index]:.17g}"
                        for name in columns
                    ],
                ]
            )

    smoothed_columns = {}
    with smoothed_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            [
                "episode",
                *[
                    name.replace(
                        "_episode_reward",
                        f"_compressed_ma{window}_reward",
                    )
                    for name in columns
                ],
            ]
        )
        for name in columns:
            mean = rolling_mean_including_episode_one(
                rewards[name],
                window,
            )
            smoothed_columns[name] = compress_rewards(mean)
        for index, episode in enumerate(episodes):
            writer.writerow(
                [
                    int(episode),
                    *[
                        f"{smoothed_columns[name][index]:.17g}"
                        for name in columns
                    ],
                ]
            )

    arrays: dict[str, np.ndarray] = {"episode": episodes}
    for name in columns:
        safe = name.replace("_episode_reward", "")
        arrays[f"{safe}_raw"] = rewards[name]
        arrays[f"{safe}_compressed"] = compress_rewards(rewards[name])
        arrays[f"{safe}_compressed_ma{window}"] = smoothed_columns[name]
    npz_path = source_dir / "v15_e2e_reward_curves_source.npz"
    np.savez_compressed(npz_path, **arrays)
    return {
        "raw_wide_csv": str(source_path.resolve()),
        "compressed_wide_csv": str(compressed_path.resolve()),
        "smoothed_wide_csv": str(smoothed_path.resolve()),
        "source_npz": str(npz_path.resolve()),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--window", type=int, default=DEFAULT_WINDOW)
    args = parser.parse_args(argv)
    if args.window <= 0:
        raise ValueError("--window must be positive")

    source_path = args.source.resolve()
    output_root = args.output.resolve()
    episodes, rewards = load_rewards(source_path)
    source_files = write_source_data(
        source_path=source_path,
        episodes=episodes,
        rewards=rewards,
        window=args.window,
        output_root=output_root,
    )
    figures = {
        level: plot_level(
            episodes=episodes,
            rewards=rewards,
            level=level,
            window=args.window,
            output_root=output_root,
        )
        for level in LEVELS
    }
    manifest = {
        "schema_version": 1,
        "dataset": "V15 end-to-end training reward curves",
        "source_raw_wide_csv": str(source_path),
        "source_raw_wide_sha256": sha256_file(source_path),
        "episodes": {
            "count": int(len(episodes)),
            "first": int(episodes[0]),
            "last": int(episodes[-1]),
        },
        "moving_average": {
            "window_episodes": args.window,
            "min_periods": 1,
            "computed_on": "uncompressed raw episode reward",
            "preserves_episode_one": True,
        },
        "display_compression": {
            "threshold": COMPRESSION_THRESHOLD,
            "scale": COMPRESSION_SCALE,
            "formula": (
                "r<-400: -400 - 70*ln(1+(-400-r)/70); "
                "otherwise r"
            ),
            "raw_traces_plotted": False,
            "curves_plotted": "20-episode moving average only",
        },
        "drm_ho_reward_source": {
            "mode": "Lookahead-Off",
            "levels": {
                level: {
                    "training_history": str(
                        (
                            LOOKAHEAD_OFF_DRM_ROOT
                            / level
                            / "training_history.npz"
                        ).resolve()
                    ),
                    "training_history_sha256": sha256_file(
                        LOOKAHEAD_OFF_DRM_ROOT
                        / level
                        / "training_history.npz"
                    ),
                    "run_config": str(
                        (
                            LOOKAHEAD_OFF_DRM_ROOT
                            / level
                            / "run_config.json"
                        ).resolve()
                    ),
                }
                for level in LEVELS
            },
        },
        "legend_mapping": {
            algorithm.key: algorithm.paper_label
            for algorithm in ALGORITHMS
        },
        "plot_style": {
            "figure_size_in": list(FIGURE_SIZE_IN),
            "legend_position": "inside lower right",
            "background_grid": False,
            "y_axis_label": Y_LABEL,
            "x_axis_episode_one_visible": True,
            "x_limits": list(X_LIMITS),
            "y_limits": list(Y_LIMITS),
            "y_ticks": Y_TICKS.tolist(),
        },
        "source_files": source_files,
        "figures": figures,
    }
    (output_root / "figure_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
