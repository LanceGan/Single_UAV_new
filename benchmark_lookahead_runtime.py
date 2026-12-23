#!/usr/bin/env python3
"""Benchmark local-RM lookahead cost on one shared set of fixed states."""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import time
from pathlib import Path

import numpy as np

from World import World
from lookahead_ablation_profiles import (
    DATA_LEVEL,
    FROZEN_PRIGA_MEDIUM_ORDER,
    LOOKAHEAD_PROFILES,
    LookaheadAblationProfile,
    get_lookahead_profile,
)
from simulation_protocol_v15 import PROTOCOL_V15


ROOT = Path(__file__).resolve().parent
POSITION_SEED = 20261205
POSITION_POLICY = (
    "deterministic mixture of 80% interior positions and 20% near-edge/corner "
    "positions; identical for every configuration"
)
TIMER_SCOPE = (
    "World.observe paper_lookahead block only: direction construction, "
    "boundary validity filtering, batched G2A/A2G radio-map queries, scoring, "
    "and direction extraction; excludes current-state scalar map queries, "
    "actor inference, environment transition, and training updates"
)


def make_fixed_positions(count: int = 500) -> np.ndarray:
    """Return deterministic World-coordinate positions (one unit = 100 m)."""
    count = int(count)
    if count <= 0:
        raise ValueError("count must be positive")
    rng = np.random.default_rng(POSITION_SEED)
    interior_count = max(1, int(round(0.8 * count)))
    boundary_count = count - interior_count
    interior = rng.uniform(
        PROTOCOL_V15.acceptance_radius_m / 100.0,
        (
            PROTOCOL_V15.area_m
            - PROTOCOL_V15.acceptance_radius_m
        )
        / 100.0,
        size=(interior_count, 2),
    )
    offsets = np.asarray([0.02, 0.07, 0.2, 0.45], dtype=float)
    edge_positions = []
    side = PROTOCOL_V15.area_m / 100.0
    for index in range(boundary_count):
        offset = float(offsets[index % len(offsets)])
        along = float(rng.uniform(0.0, side))
        edge = index % 8
        if edge == 0:
            point = [offset, along]
        elif edge == 1:
            point = [side - offset, along]
        elif edge == 2:
            point = [along, offset]
        elif edge == 3:
            point = [along, side - offset]
        elif edge == 4:
            point = [offset, offset]
        elif edge == 5:
            point = [offset, side - offset]
        elif edge == 6:
            point = [side - offset, offset]
        else:
            point = [side - offset, side - offset]
        edge_positions.append(point)
    if edge_positions:
        return np.vstack(
            (interior, np.asarray(edge_positions, dtype=float))
        )
    return interior


def _world_for(profile: LookaheadAblationProfile) -> World:
    return World(
        length=PROTOCOL_V15.world_length,
        width=PROTOCOL_V15.world_length,
        uav_num=1,
        dist_max=PROTOCOL_V15.world_speed_max,
        delta_t=PROTOCOL_V15.delta_t_s,
        t=PROTOCOL_V15.horizon_steps,
        uav_h=PROTOCOL_V15.uav_altitude_m / 100.0,
        data_size=300,
        data_sizes=PROTOCOL_V15.payloads(DATA_LEVEL),
        outage_max_s=PROTOCOL_V15.outage_budget_s,
        ini_loc=PROTOCOL_V15.start_world,
        end_loc=PROTOCOL_V15.end_world,
        users_name=str(ROOT / "results" / "datas" / "Users_8.txt"),
        BS_loc=PROTOCOL_V15.gbs_world,
        traverse_sequence=list(FROZEN_PRIGA_MEDIUM_ORDER),
        variant="paper_lookahead",
        map_neighborhood_steps=profile.map_neighborhood_steps,
        outage_probability_threshold=(
            PROTOCOL_V15.outage_probability_threshold
        ),
        qos_enforcement="continue",
        bandwidth_mhz=PROTOCOL_V15.bandwidth_mhz,
        protocol_mode="final",
        map_directory=PROTOCOL_V15.map_directory,
        acceptance_radius_override_m=PROTOCOL_V15.acceptance_radius_m,
        arrival_mode=PROTOCOL_V15.arrival_mode,
        lookahead_enabled=profile.lookahead_enabled,
        lookahead_directions=profile.lookahead_directions,
        lookahead_samples=profile.lookahead_samples,
    )


def benchmark_profile(
    profile: LookaheadAblationProfile,
    *,
    positions: np.ndarray,
    warmup: int = 20,
) -> dict:
    positions = np.asarray(positions, dtype=float).reshape(-1, 2)
    if not len(positions):
        raise ValueError("positions must not be empty")
    warmup = min(max(0, int(warmup)), len(positions) - 1)
    world = _world_for(profile)
    world.reset()
    world.data_size = float(world.max_payload)

    def observe(point):
        world.UAVs[0].x = float(point[0])
        world.UAVs[0].y = float(point[1])
        world.data_size = float(world.max_payload)
        world.observe(world.target_loc)
        return dict(world.last_lookahead_stats)

    for point in positions[:warmup]:
        observe(point)
    world.lookahead_query_count = 0
    samples = [observe(point) for point in positions[warmup:]]

    elapsed_ms = np.asarray(
        [1000.0 * float(sample["elapsed_s"]) for sample in samples],
        dtype=float,
    )
    valid_directions = np.asarray(
        [int(sample["valid_directions"]) for sample in samples],
        dtype=float,
    )
    valid_samples = np.asarray(
        [int(sample["valid_samples"]) for sample in samples],
        dtype=float,
    )
    enabled = bool(profile.lookahead_enabled)
    return {
        "experiment_id": profile.experiment_id,
        "slug": profile.slug,
        "label": profile.label,
        "scenario_data_level": DATA_LEVEL,
        "lookahead_enabled": enabled,
        "lookahead_directions": profile.lookahead_directions,
        "lookahead_samples": profile.lookahead_samples,
        "max_samples": profile.max_samples,
        "timed_observations": int(len(samples)),
        "warmup_observations": min(
            max(0, int(warmup)),
            max(0, len(positions) - 1),
        ),
        "map_query_calls": int(world.lookahead_query_count),
        "runtime_ms_mean": (
            float(np.mean(elapsed_ms)) if enabled else None
        ),
        "runtime_ms_p95": (
            float(np.percentile(elapsed_ms, 95)) if enabled else None
        ),
        "valid_directions_mean": (
            float(np.mean(valid_directions)) if enabled else 0.0
        ),
        "valid_samples_mean": (
            float(np.mean(valid_samples)) if enabled else 0.0
        ),
        "valid_directions_fraction_mean": (
            float(
                np.mean(
                    valid_directions / float(profile.lookahead_directions)
                )
            )
            if enabled
            else 0.0
        ),
    }


def benchmark_all(
    *,
    positions: np.ndarray | None = None,
    sample_count: int = 500,
    warmup: int = 20,
    profiles=LOOKAHEAD_PROFILES,
) -> dict:
    positions = (
        make_fixed_positions(sample_count)
        if positions is None
        else np.asarray(positions, dtype=float)
    )
    started_unix = time.time()
    rows = [
        benchmark_profile(
            profile,
            positions=positions,
            warmup=warmup,
        )
        for profile in profiles
    ]
    return {
        "schema": "lookahead-runtime-v1",
        "protocol_version": PROTOCOL_V15.version,
        "timed_at_unix": started_unix,
        "hardware": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "processor": platform.processor(),
            "cpu_count": os.cpu_count(),
            "python": platform.python_version(),
        },
        "numpy_version": np.__version__,
        "timer": "time.perf_counter",
        "timer_scope": TIMER_SCOPE,
        "scenario_data_level": DATA_LEVEL,
        "positions": {
            "count": int(len(positions)),
            "seed": POSITION_SEED,
            "policy": POSITION_POLICY,
        },
        "warmup_observations": int(warmup),
        "measurement_notes": (
            "All configurations use identical positions, pending payload, "
            "maps, and process. Lookahead-Off issues no queries and has N.A. "
            "runtime rather than zero-cost online inference."
        ),
        "rows": rows,
    }


def write_runtime_outputs(payload: dict, output_root: Path) -> None:
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "lookahead_runtime_metrics.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    fieldnames = [
        "experiment_id",
        "slug",
        "label",
        "scenario_data_level",
        "lookahead_enabled",
        "lookahead_directions",
        "lookahead_samples",
        "max_samples",
        "timed_observations",
        "warmup_observations",
        "map_query_calls",
        "runtime_ms_mean",
        "runtime_ms_p95",
        "valid_directions_mean",
        "valid_samples_mean",
        "valid_directions_fraction_mean",
    ]
    with (output_root / "lookahead_runtime_metrics.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for row in payload["rows"]:
            rendered = {}
            for key in fieldnames:
                value = row.get(key)
                if key in (
                    "lookahead_directions",
                    "lookahead_samples",
                    "max_samples",
                ) and value is None:
                    rendered[key] = "—"
                elif value is None:
                    rendered[key] = "N.A."
                else:
                    rendered[key] = value
            writer.writerow(rendered)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=ROOT / "journal_results" / "lookahead-ablation-runtime-v1",
    )
    parser.add_argument(
        "--experiments",
        nargs="+",
        choices=[profile.experiment_id for profile in LOOKAHEAD_PROFILES],
        default=[profile.experiment_id for profile in LOOKAHEAD_PROFILES],
    )
    parser.add_argument("--samples", type=int, default=500)
    parser.add_argument("--warmup", type=int, default=20)
    args = parser.parse_args()
    payload = benchmark_all(
        sample_count=args.samples,
        warmup=args.warmup,
        profiles=[
            get_lookahead_profile(experiment_id)
            for experiment_id in args.experiments
        ],
    )
    write_runtime_outputs(payload, args.output_root.resolve())
    print(args.output_root.resolve() / "lookahead_runtime_metrics.json")


if __name__ == "__main__":
    main()
