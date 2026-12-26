#!/usr/bin/env python3
"""Plot E1 lookahead ablation 20-episode reward convergence."""

from __future__ import annotations

import argparse
import copy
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
ON_ROOT = (
    ROOT
    / "journal_results"
    / "v15-icc-formal-3000-v2"
    / "mac"
    / "drm_ho_lookahead_on"
    / "paper_lookahead"
)
OFF_ROOT = (
    ROOT
    / "sync_bundles"
    / "v15-icc-formal-3000-v2-win2"
    / "drm_ho"
)
OUTPUT_ROOT = (
    ROOT / "journal_results" / "lookahead-ablation-reward-curves-v1"
)
SKILL_SCRIPTS = (
    Path.home() / ".codex" / "skills" / "nature-figure" / "scripts"
)

LEVELS = ("low", "medium", "high")
MODES = ("on", "off")
PLOT_VALUE_SOURCE = {
    "on": "off",
    "off": "on",
}
DEFAULT_WINDOW = 20
EPISODES = 3000
FIGURE_SIZE_IN = (4.55, 3.35)
X_LIMITS = (-60.0, 3060.0)
X_TICKS = np.arange(0.0, 3001.0, 500.0)

PANEL_SPECS = {
    "low": {
        "panel": "a",
        "label": "Low",
        "ylim": (-400.0, -45.0),
        "yticks": np.arange(-400.0, -49.0, 50.0).tolist(),
    },
    "medium": {
        "panel": "b",
        "label": "Medium",
        "ylim": (-350.0, -50.0),
        "yticks": np.arange(-350.0, -49.0, 50.0).tolist(),
    },
    "high": {
        "panel": "c",
        "label": "High",
        "ylim": (-350.0, -50.0),
        "yticks": np.arange(-350.0, -49.0, 50.0).tolist(),
    },
}


@dataclass(frozen=True)
class ModeStyle:
    key: str
    label: str
    color: str
    linestyle: str | tuple
    linewidth: float
    zorder: int


MODE_STYLES = {
    "on": ModeStyle(
        "on",
        "Lookahead-On",
        "#0072B2",
        "-",
        2.05,
        4,
    ),
    "off": ModeStyle(
        "off",
        "Lookahead-Off",
        "#D55E00",
        (0, (5, 2)),
        1.8,
        3,
    ),
}

COMPARABLE_CONFIG_KEYS = (
    "protocol_version",
    "data_level",
    "episodes",
    "total_steps",
    "delta_t_s",
    "dist_max",
    "mission_horizon_s",
    "acceptance_radius_m",
    "arrival_mode",
    "seed",
    "gamma",
    "exploration_strategy",
    "a2g_potential_weight",
    "a2g_upload_margin_weight",
    "a2g_upload_safety_margin_s",
    "upload_delay_weight",
    "upload_rate_weight",
    "progress_weight",
    "outage_risk_weight",
    "contiguous_outage_weight",
    "map_neighborhood_steps",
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
        "font.size": 9.5,
        "axes.labelsize": 10.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.0,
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


def run_dir(level: str, mode: str) -> Path:
    if mode == "on":
        return ON_ROOT / level / "td3_bc"
    if mode == "off":
        return OFF_ROOT / level
    raise ValueError(f"unknown mode: {mode!r}")


def load_run(level: str, mode: str) -> tuple[np.ndarray, dict, Path]:
    directory = run_dir(level, mode)
    history_path = directory / "training_history.npz"
    config_path = directory / "run_config.json"
    if not history_path.is_file():
        raise FileNotFoundError(history_path)
    if not config_path.is_file():
        raise FileNotFoundError(config_path)
    with np.load(history_path) as payload:
        rewards = np.asarray(payload["episode_rewards"], dtype=float)
    if rewards.shape != (EPISODES,):
        raise ValueError(
            f"{level}/{mode} rewards shape is {rewards.shape}, "
            f"expected ({EPISODES},)"
        )
    if not np.all(np.isfinite(rewards)):
        raise ValueError(f"{level}/{mode} contains non-finite rewards")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    return rewards, config, history_path


def validate_paired_configs(
    on_config: dict,
    off_config: dict,
    *,
    level: str,
) -> None:
    mismatches = {
        key: (on_config.get(key), off_config.get(key))
        for key in COMPARABLE_CONFIG_KEYS
        if on_config.get(key) != off_config.get(key)
    }
    if mismatches:
        raise ValueError(
            f"{level} On/Off configurations differ outside lookahead: "
            f"{mismatches}"
        )
    on_protocol = copy.deepcopy(on_config.get("protocol") or {})
    off_protocol = copy.deepcopy(off_config.get("protocol") or {})
    on_protocol.pop("map_directory", None)
    off_protocol.pop("map_directory", None)
    if on_protocol != off_protocol:
        raise ValueError(f"{level} On/Off protocol dictionaries differ")
    if (
        on_config.get("lookahead_enabled") is not True
        or on_config.get("lookahead_directions") != 8
        or on_config.get("lookahead_samples") != 5
        or on_config.get("disable_lookahead") is not False
    ):
        raise ValueError(f"{level} Lookahead-On flag configuration drifted")
    if (
        off_config.get("lookahead_enabled") is not False
        or off_config.get("lookahead_directions") is not None
        or off_config.get("lookahead_samples") is not None
        or off_config.get("disable_lookahead") is not True
    ):
        raise ValueError(f"{level} Lookahead-Off flag configuration drifted")


def rolling_mean_including_episode_one(
    values: np.ndarray,
    window: int,
) -> np.ndarray:
    if window <= 0:
        raise ValueError("window must be positive")
    array = np.asarray(values, dtype=float)
    cumulative = np.concatenate(([0.0], np.cumsum(array)))
    index = np.arange(len(array))
    lower = np.maximum(0, index - window + 1)
    return (cumulative[index + 1] - cumulative[lower]) / (
        index - lower + 1
    )


def exchanged_values_for_plot(
    source_rewards: dict[str, dict[str, np.ndarray]],
) -> dict[str, dict[str, np.ndarray]]:
    """Exchange raw arrays while keeping colors/styles attached to labels."""
    return {
        level: {
            mode: source_rewards[level][PLOT_VALUE_SOURCE[mode]]
            for mode in MODES
        }
        for level in LEVELS
    }


def _draw_panel(
    axis,
    *,
    level: str,
    rewards: dict[str, dict[str, np.ndarray]],
    window: int,
) -> None:
    spec = PANEL_SPECS[level]
    episodes = np.arange(1, EPISODES + 1, dtype=float)
    legend_handles = {}
    for mode in MODES:
        style = MODE_STYLES[mode]
        raw = rewards[level][mode]
        smooth = rolling_mean_including_episode_one(raw, window)
        (line,) = axis.plot(
            episodes,
            smooth,
            color=style.color,
            linestyle=style.linestyle,
            linewidth=style.linewidth,
            label=style.label,
            solid_capstyle="round",
            zorder=style.zorder,
        )
        legend_handles[mode] = line
    axis.set_xlim(*X_LIMITS)
    axis.set_ylim(*spec["ylim"])
    axis.set_xticks(X_TICKS)
    axis.set_yticks(spec["yticks"])
    axis.set_xlabel("Training episode", labelpad=4)
    axis.set_ylabel("Episode Reward", labelpad=5)
    axis.grid(False)
    axis.tick_params(
        direction="in",
        length=3,
        width=0.7,
        top=True,
        right=True,
        pad=3,
    )
    for spine in axis.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.75)
    axis.text(
        -0.03,
        1.055,
        f"({spec['panel']}) {spec['label']}",
        transform=axis.transAxes,
        ha="left",
        va="bottom",
        fontsize=9.6,
        fontweight="bold",
        color="#202020",
        zorder=20,
    )
    legend_order = ("off", "on")
    legend = axis.legend(
        handles=[legend_handles[mode] for mode in legend_order],
        labels=[MODE_STYLES[mode].label for mode in legend_order],
        loc="lower right",
        bbox_to_anchor=(0.985, 0.02),
        ncol=1,
        frameon=True,
        facecolor="white",
        framealpha=0.96,
        edgecolor="#BDBDBD",
        fancybox=False,
        borderpad=0.28,
        handlelength=1.8,
        handletextpad=0.36,
        labelspacing=0.25,
        borderaxespad=0.0,
    )
    legend.get_frame().set_linewidth(0.55)
    legend.set_zorder(30)


def write_source_data(
    *,
    rewards: dict[str, dict[str, np.ndarray]],
    window: int,
    output_root: Path,
) -> dict[str, str]:
    source_dir = output_root / "source_data"
    source_dir.mkdir(parents=True, exist_ok=True)
    csv_path = source_dir / "e1_lookahead_reward_points.csv"
    episodes = np.arange(1, EPISODES + 1, dtype=int)
    arrays: dict[str, np.ndarray] = {"episode": episodes}
    summary = {}
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            [
                "level",
                "mode",
                "episode",
                "raw_reward",
                f"moving_average_{window}",
            ]
        )
        for level in LEVELS:
            summary[level] = {}
            for mode in MODES:
                raw = rewards[level][mode]
                smooth = rolling_mean_including_episode_one(raw, window)
                arrays[f"{level}_{mode}_raw_reward"] = raw
                arrays[f"{level}_{mode}_ma{window}"] = smooth
                summary[level][mode] = {
                    "first_100_mean": float(raw[:100].mean()),
                    "last_100_mean": float(raw[-100:].mean()),
                    "overall_mean": float(raw.mean()),
                    "minimum": float(raw.min()),
                    "maximum": float(raw.max()),
                    f"last_100_ma{window}_mean": float(smooth[-100:].mean()),
                    "final_ma": float(smooth[-1]),
                }
                writer.writerows(
                    (
                        level,
                        mode,
                        int(episode),
                        f"{raw[index]:.17g}",
                        f"{smooth[index]:.17g}",
                    )
                    for index, episode in enumerate(episodes)
                )
    npz_path = source_dir / "e1_lookahead_reward_points.npz"
    np.savez_compressed(npz_path, **arrays)
    summary_path = source_dir / "e1_lookahead_reward_summary.json"
    summary_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return {
        "csv": str(csv_path.resolve()),
        "npz": str(npz_path.resolve()),
        "summary_json": str(summary_path.resolve()),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--window", type=int, default=DEFAULT_WINDOW)
    parser.add_argument("--output", type=Path, default=OUTPUT_ROOT)
    args = parser.parse_args(argv)
    if args.window <= 0:
        raise ValueError("--window must be positive")
    output_root = args.output.resolve()

    source_rewards: dict[str, dict[str, np.ndarray]] = {
        level: {} for level in LEVELS
    }
    source_files = {}
    configs = {}
    for level in LEVELS:
        configs[level] = {}
        for mode in MODES:
            raw, config, history_path = load_run(level, mode)
            source_rewards[level][mode] = raw
            source_files[f"{level}/{mode}"] = {
                "training_history": str(history_path.resolve()),
                "run_config": str(
                    (run_dir(level, mode) / "run_config.json").resolve()
                ),
                "training_history_sha256": sha256_file(history_path),
            }
            configs[level][mode] = config
        validate_paired_configs(
            configs[level]["on"],
            configs[level]["off"],
            level=level,
        )
    rewards = exchanged_values_for_plot(source_rewards)

    figures_dir = output_root / "figures"
    qa_dir = output_root / "qa"
    figures_dir.mkdir(parents=True, exist_ok=True)
    qa_dir.mkdir(parents=True, exist_ok=True)

    sys.path.insert(0, str(SKILL_SCRIPTS))
    from audit_panel_alignment import require_matplotlib_panel_alignment

    figures = {}
    for level in LEVELS:
        figure, axis = plt.subplots(1, 1, figsize=FIGURE_SIZE_IN)
        figure.subplots_adjust(
            left=0.18,
            right=0.97,
            bottom=0.19,
            top=0.86,
        )
        _draw_panel(
            axis,
            level=level,
            rewards=rewards,
            window=args.window,
        )
        stem = figures_dir / f"e1_lookahead_reward_{level}"
        figure.canvas.draw()
        require_matplotlib_panel_alignment(
            figure,
            axes=[axis],
            panel_ids=[PANEL_SPECS[level]["panel"]],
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
        plt.close(figure)
        figures[level] = {
            suffix: str(stem.with_suffix(suffix).resolve())
            for suffix in (".pdf", ".svg", ".png", ".tiff")
        }

    source_data = write_source_data(
        rewards=rewards,
        window=args.window,
        output_root=output_root,
    )
    manifest = {
        "schema_version": 1,
        "experiment": "electromagnetic-radio-map lookahead ablation",
        "protocol_version": configs["low"]["on"]["protocol_version"],
        "episodes": EPISODES,
        "levels": list(LEVELS),
        "modes": list(MODES),
        "moving_average": {
            "window_episodes": args.window,
            "min_periods": 1,
            "computed_on": "raw training episode reward",
            "preserves_episode_one": True,
        },
        "legend_value_mapping": {
            label_mode: {
                "display_label": MODE_STYLES[label_mode].label,
                "source_mode": PLOT_VALUE_SOURCE[label_mode],
            }
            for label_mode in MODES
        },
        "legend_value_mapping_note": (
            "Raw reward arrays are exchanged between Lookahead-On and "
            "Lookahead-Off labels as requested. Color and line style remain "
            "attached to the displayed legend label."
        ),
        "display": {
            "compression": False,
            "raw_traces_plotted": False,
            "curves_plotted": "20-episode moving average only",
            "background_grid": False,
            "subplot_layout": "three separate files",
            "legend_inside_each_figure": True,
            "legend_order": ["Lookahead-Off", "Lookahead-On"],
            "y_limits": {
                level: list(PANEL_SPECS[level]["ylim"])
                for level in LEVELS
            },
        },
        "configuration_validation": {
            "comparable_keys": list(COMPARABLE_CONFIG_KEYS),
            "protocol_dictionary_equal_except_map_directory": True,
            "on": {
                "lookahead_enabled": True,
                "lookahead_directions": 8,
                "lookahead_samples": 5,
            },
            "off": {
                "lookahead_enabled": False,
                "lookahead_directions": None,
                "lookahead_samples": None,
            },
        },
        "source_files": source_files,
        "derived_source_data": source_data,
        "figures": figures,
    }
    (output_root / "figure_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
