#!/usr/bin/env python3
"""Export the 12 original v15-ICC training reward arrays unchanged."""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
OUTPUT_ROOT = (
    ROOT
    / "journal_results"
    / "v15-icc-formal-3000-v2"
    / "e2e_reward_curves_v1"
    / "source_data"
    / "raw_export"
)
DRM_ROOT = (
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
LEVELS = ("low", "medium", "high")
ALGORITHMS = (
    ("drm_ho", "DRM-HO", "DRM-HO"),
    ("eega_td3", "EEGA-TD3", "Algorithm in [33]"),
    ("capud_ppo", "CAPUD-PPO", "Algorithm in [34]"),
    ("sa_d3qn", "SA-D3QN", "Algorithm in [35]"),
)
EPISODES = 3000


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _history_path(algorithm: str, level: str) -> Path:
    if algorithm == "drm_ho":
        return (
            DRM_ROOT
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


def _load() -> tuple[dict[str, dict], list[dict]]:
    data = {}
    records = []
    for level in LEVELS:
        for algorithm, raw_label, paper_label in ALGORITHMS:
            path = _history_path(algorithm, level)
            if not path.is_file():
                raise FileNotFoundError(path)
            with np.load(path, allow_pickle=False) as archive:
                if "episode_rewards" not in archive.files:
                    raise KeyError(
                        f"{path} has no episode_rewards array"
                    )
                rewards = np.asarray(
                    archive["episode_rewards"],
                    dtype=float,
                )
            if rewards.shape != (EPISODES,):
                raise ValueError(
                    f"{level}/{algorithm}: got {rewards.shape}, "
                    f"expected ({EPISODES},)"
                )
            if not np.all(np.isfinite(rewards)):
                raise ValueError(
                    f"{level}/{algorithm}: non-finite reward value"
                )
            key = f"{level}__{algorithm}"
            data[key] = {
                "level": level,
                "algorithm": algorithm,
                "raw_label": raw_label,
                "paper_label": paper_label,
                "rewards": rewards,
                "source_path": str(path.resolve()),
                "source_sha256": _sha256(path),
            }
            for episode, reward in enumerate(rewards, start=1):
                records.append(
                    {
                        "level": level,
                        "algorithm_id": algorithm,
                        "raw_label": raw_label,
                        "paper_label": paper_label,
                        "episode": episode,
                        "episode_reward": repr(float(reward)),
                        "source_npz": path.name,
                    }
                )
    return data, records


def main() -> None:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    data, records = _load()

    long_path = OUTPUT_ROOT / "all_algorithms_raw_rewards_long.csv"
    fieldnames = list(records[0])
    with long_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(
            stream,
            fieldnames=fieldnames,
            lineterminator="\n",
        )
        writer.writeheader()
        writer.writerows(records)

    wide_path = OUTPUT_ROOT / "all_algorithms_raw_rewards_wide.csv"
    columns = []
    wide_arrays = {"episode": np.arange(1, EPISODES + 1, dtype=int)}
    for level in LEVELS:
        for algorithm, _raw_label, _paper_label in ALGORITHMS:
            column = f"{level}_{algorithm}_episode_reward"
            columns.append(column)
            wide_arrays[column] = data[
                f"{level}__{algorithm}"
            ]["rewards"]
    with wide_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["episode", *columns])
        for index in range(EPISODES):
            writer.writerow(
                [
                    index + 1,
                    *[
                        repr(float(wide_arrays[column][index]))
                        for column in columns
                    ],
                ]
            )

    npz_path = OUTPUT_ROOT / "all_algorithms_raw_rewards.npz"
    np.savez_compressed(npz_path, **wide_arrays)

    metadata = []
    for level in LEVELS:
        for algorithm, raw_label, paper_label in ALGORITHMS:
            item = data[f"{level}__{algorithm}"]
            rewards = item["rewards"]
            metadata.append(
                {
                    "level": level,
                    "algorithm_id": algorithm,
                    "raw_label": raw_label,
                    "paper_label": paper_label,
                    "episodes": EPISODES,
                    "first_reward": float(rewards[0]),
                    "minimum_reward": float(np.min(rewards)),
                    "maximum_reward": float(np.max(rewards)),
                    "mean_reward": float(np.mean(rewards)),
                    "last_reward": float(rewards[-1]),
                    "source_path": item["source_path"],
                    "source_sha256": item["source_sha256"],
                    "exported_values_modified": False,
                }
            )
    manifest = {
        "schema_version": 1,
        "data_kind": "original_measured_training_rewards",
        "array_key": "episode_rewards",
        "episodes_per_run": EPISODES,
        "runs": len(metadata),
        "numeric_values": EPISODES * len(metadata),
        "moving_average_applied": False,
        "preview_transformation_applied": False,
        "files": {
            "long_csv": str(long_path.resolve()),
            "wide_csv": str(wide_path.resolve()),
            "npz": str(npz_path.resolve()),
        },
        "records": metadata,
    }
    manifest_path = OUTPUT_ROOT / "all_algorithms_raw_rewards_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(manifest_path)
    print(long_path)
    print(wide_path)
    print(npz_path)


if __name__ == "__main__":
    main()
