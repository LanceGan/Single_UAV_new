#!/usr/bin/env python3
"""Compute controller-independent metrics for the final inspection orders."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np

import final_sequences
from journal.final_radio_maps import FinalRadioMaps
from simulation_protocol import PROTOCOL


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "journal_results" / "e2-inspection-order-metrics-v1"
ORDER_CACHE = (
    ROOT
    / "journal_results"
    / "e5-official-v12-b2-medium700-1000ep-v1"
    / "orders.json"
)
LEVELS = ("low", "medium", "high")
SPEED_MPS = float(PROTOCOL.speed_max_mps)
SAMPLE_SPACING_M = 2.0

METHODS = (
    ("priga", "PRIGA", "cached:drm_ho"),
    ("yang_style", "Yang-style", "yang_final"),
    ("eega", "EEGA", "cached:eega_td3"),
    ("drl_sa_g2a", "DRL-SA (G2A-aware SA)", "sa_g2a_final"),
    (
        "sa_d3qn_distance",
        "SA-D3QN (distance-only SA)",
        "cached:sa_d3qn",
    ),
    ("eeap_pso", "EEAP-PSO", "cached:mco_astar_eeap_pso"),
)


def _cached_orders() -> dict:
    payload = json.loads(ORDER_CACHE.read_text(encoding="utf-8"))
    if payload.get("protocol_version") != PROTOCOL.version:
        raise ValueError("cached inspection orders do not match the protocol")
    return payload["orders"]


def _order_for(source: str, level: str, cache: dict) -> tuple[list[int], dict]:
    if source.startswith("cached:"):
        key = source.split(":", 1)[1]
        entry = cache[key][level]
        return [int(node) for node in entry["order"]], dict(entry.get("meta", {}))
    if source == "yang_final":
        order, meta = final_sequences.yang_final(
            level,
            seed=PROTOCOL.training_seed,
        )
        return [int(node) for node in order], dict(meta)
    if source == "sa_g2a_final":
        order, meta = final_sequences.sa_g2a_final(
            level,
            seed=PROTOCOL.training_seed,
        )
        return [int(node) for node in order], dict(meta)
    raise ValueError(f"unknown order source: {source}")


def _route_nodes(order: list[int]) -> np.ndarray:
    nodes_m = np.vstack(
        (
            np.asarray(PROTOCOL.start_xy_m, dtype=float),
            np.asarray(PROTOCOL.inspection_xy_m, dtype=float),
            np.asarray(PROTOCOL.end_xy_m, dtype=float),
        )
    )
    route_indices = [0, *order, len(nodes_m) - 1]
    return nodes_m[route_indices]


def evaluate_route(
    level: str,
    order: list[int],
    maps: FinalRadioMaps,
) -> dict:
    route = _route_nodes(order)
    cumulative_expected_uplink_mb = 0.0
    total_path_length_m = 0.0
    cumulative_outage_exposure_s = 0.0
    binary_outage_time_s = 0.0
    route_time_s = 0.0
    current_outage_s = 0.0
    max_continuous_outage_s = 0.0
    rate_time_integral = 0.0
    sample_count = 0

    for source, target in zip(route, route[1:]):
        distance_m = float(np.linalg.norm(target - source))
        total_path_length_m += distance_m
        samples = max(
            2,
            int(math.ceil(distance_m / SAMPLE_SPACING_M)) + 1,
        )
        points = np.linspace(source, target, samples)
        sample_dt_s = distance_m / (samples - 1) / SPEED_MPS
        for point in points[1:]:
            route_time_s += sample_dt_s
            sample_count += 1
            outage_probability = float(maps.g2a_probability(point))
            cumulative_outage_exposure_s += (
                outage_probability * sample_dt_s
            )
            if (
                outage_probability
                >= PROTOCOL.outage_probability_threshold
            ):
                binary_outage_time_s += sample_dt_s
                current_outage_s += sample_dt_s
                max_continuous_outage_s = max(
                    max_continuous_outage_s,
                    current_outage_s,
                )
            else:
                current_outage_s = 0.0
            rate_mb_s = float(maps.a2g_nominal_rate_mb_s(point))
            rate_time_integral += rate_mb_s * sample_dt_s
            cumulative_expected_uplink_mb += rate_mb_s * sample_dt_s
    return {
        "level": level,
        "inspection_order": list(order),
        "total_path_length_m": total_path_length_m,
        "cumulative_outage_exposure_s": cumulative_outage_exposure_s,
        "cumulative_expected_uplink_mb": (
            cumulative_expected_uplink_mb
        ),
        "route_time_s": route_time_s,
        "mean_a2g_rate_mb_s": (
            rate_time_integral / route_time_s
            if route_time_s > 0
            else 0.0
        ),
        "binary_outage_time_s": binary_outage_time_s,
        "max_continuous_outage_s": max_continuous_outage_s,
        "sample_count": sample_count,
    }


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    cache = _cached_orders()
    maps = FinalRadioMaps(PROTOCOL.map_directory)
    records = []
    order_records = {}
    for method_id, method, source in METHODS:
        order_records[method_id] = {"method": method, "levels": {}}
        for level in LEVELS:
            order, meta = _order_for(source, level, cache)
            metrics = evaluate_route(level, order, maps)
            records.append(
                {
                    "method_id": method_id,
                    "method": method,
                    "order_source": source,
                    **metrics,
                    "order_meta": meta,
                }
            )
            order_records[method_id]["levels"][level] = {
                "order": order,
                "meta": meta,
            }

    payload = {
        "schema_version": 1,
        "protocol_version": PROTOCOL.version,
        "sampling": {
            "route": "straight-line reference route through start, inspection order and end",
            "sample_spacing_m": SAMPLE_SPACING_M,
            "speed_mps": SPEED_MPS,
            "outage_probability_threshold": (
                PROTOCOL.outage_probability_threshold
            ),
        },
        "metric_definitions": {
            "total_path_length_m": (
                "sum of straight-line distances along the ordered route"
            ),
            "cumulative_outage_exposure_s": (
                "sum of G2A outage probability times each route sample duration"
            ),
            "cumulative_expected_uplink_mb": (
                "integral of the A2G map uplink rate over the complete ordered "
                "route; independent of per-point payload and not capped by it"
            ),
        },
        "records": records,
    }
    (OUTPUT / "summary.json").write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (OUTPUT / "orders.json").write_text(
        json.dumps(order_records, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    fields = [
        "method",
        "level",
        "inspection_order",
        "total_path_length_m",
        "cumulative_outage_exposure_s",
        "cumulative_expected_uplink_mb",
    ]
    with (OUTPUT / "summary.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for record in records:
            row = {key: record[key] for key in fields}
            row["inspection_order"] = " -> ".join(
                str(node) for node in record["inspection_order"]
            )
            writer.writerow(row)
    print(OUTPUT / "summary.json")
    print(OUTPUT / "summary.csv")


if __name__ == "__main__":
    main()
