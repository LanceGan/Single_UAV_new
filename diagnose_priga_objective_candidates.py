#!/usr/bin/env python3
"""Offline diagnostics for candidate PRIGA objective definitions.

This script never modifies the production PRIGA configuration.  It compares:

* ``current``: separate normalization by T_ref and the per-level U_ref;
* ``fixed_uref_140``: a shared A2G reference delay used as a scale control;
* ``shared_time``: flight and estimated upload time share T_ref;
* ``upload_gap``: shared T_ref plus the extra time needed when upload does not
  fit inside the straight-line nominal flight interval.

All route rankings are checked over all 8! permutations.  The same mutation,
crossover and rank-selection rules as production PRIGA are then applied to the
candidate objectives for search-robustness diagnostics.
"""

from __future__ import annotations

import csv
import itertools
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

import numpy as np
from scipy.stats import spearmanr

import final_sequences as sequences
from journal.final_radio_maps import FinalRadioMaps
from simulation_protocol import PROTOCOL


ROOT = Path(__file__).resolve().parent
OUTPUT_ROOT = (
    ROOT
    / "journal_results"
    / "diagnostics"
    / "priga-objective-candidates-v1"
)
E2_WEIGHTED_SUMMARY = (
    ROOT
    / "journal_results"
    / "probability-weighted-contiguous-outage-replay-v1"
    / "summary"
    / "combined_e2.json"
)
LEVELS = ("low", "medium", "high")
VARIANTS = ("current", "fixed_uref_140", "shared_time", "upload_gap")
PRIMARY_VARIANTS = ("current", "shared_time", "upload_gap")
SPEED_MPS = PROTOCOL.speed_max_mps
OUTAGE_BUDGET_S = PROTOCOL.outage_budget_s
FIXED_UPLOAD_REFERENCE_S = 140.0
GA_SEEDS = tuple(range(1, 11))
GA_POPULATION = PROTOCOL.priga_population
GA_GENERATIONS = PROTOCOL.priga_generations
EXACT_TOLERANCE = 1e-12
REPRESENTATIVE_MEDIUM_700_MB = np.asarray(
    [60, 73, 136, 125, 55, 104, 63, 84],
    dtype=float,
)
REPRESENTATIVE_HIGH_1000_MB = np.asarray(
    [102, 104, 154, 135, 129, 118, 130, 128],
    dtype=float,
)
USER_EXAMPLE_MEDIUM_SWAP = np.asarray(
    [55, 104, 63, 84, 60, 73, 136, 125],
    dtype=float,
)


@dataclass(frozen=True)
class CandidateResult:
    variant: str
    payloads: np.ndarray
    costs: np.ndarray
    flight_norm: np.ndarray
    upload_time_s: np.ndarray
    upload_gap_s: np.ndarray
    outage_norm: np.ndarray
    time_term: np.ndarray


@dataclass(frozen=True)
class PrigaProblem:
    nodes_m: np.ndarray
    features: dict[str, np.ndarray]
    flight_edge_s: np.ndarray
    upload_coeff_edge_s_per_mb: np.ndarray
    edge_flight: np.ndarray
    edge_upload_coeff: np.ndarray
    route_flight_s: np.ndarray
    route_cmax_s: np.ndarray
    route_upload_coeff_by_node: np.ndarray
    orders: np.ndarray
    order_tuples: tuple[tuple[int, ...], ...]
    order_index: dict[tuple[int, ...], int]
    flight_reference_s: float
    outage_reference_s: float


def _payloads(level: str) -> np.ndarray:
    return np.asarray(PROTOCOL.payloads(level), dtype=float)


def _build_problem() -> PrigaProblem:
    nodes_m = sequences.final_nodes_km() * 1000.0
    maps = FinalRadioMaps(PROTOCOL.map_directory)
    features = sequences._sample_edge_features(maps, nodes_m)
    flight = features["distance_m"] / SPEED_MPS
    upload_coeff = np.zeros_like(flight)
    upload_coeff[1:9, :] = 1.0 / np.maximum(
        features["mean_rate_mb_s"][1:9, :],
        1e-12,
    )
    upload_coeff[0, :] = 0.0
    upload_coeff[9, :] = 0.0

    order_tuples = tuple(itertools.permutations(range(1, 9)))
    orders = np.asarray(order_tuples, dtype=int)
    order_index = {
        tuple(int(value) for value in order): index
        for index, order in enumerate(order_tuples)
    }
    source_nodes = np.concatenate(
        (
            np.zeros((len(orders), 1), dtype=int),
            orders,
        ),
        axis=1,
    )
    target_nodes = np.concatenate(
        (
            orders,
            np.full((len(orders), 1), 9, dtype=int),
        ),
        axis=1,
    )
    edge_flight = flight[source_nodes, target_nodes]
    edge_upload_coeff = upload_coeff[source_nodes, target_nodes]
    route_flight = np.sum(edge_flight, axis=1)
    route_upload_coeff = np.zeros((len(orders), 8), dtype=float)
    for column in range(8):
        payload_edges = np.zeros((len(orders), 9), dtype=float)
        payload_edges[:, column + 1] = 1.0
        route_upload_coeff[:, column] = np.sum(
            payload_edges * edge_upload_coeff,
            axis=1,
        )
    route_cmax = np.asarray(
        [
            sequences._route_contiguous_outage_s(order, features)
            for order in order_tuples
        ],
        dtype=float,
    )
    flight_reference, _, outage_reference = sequences._priga_reference_scales(
        _payloads("low")
    )
    return PrigaProblem(
        nodes_m=nodes_m,
        features=features,
        flight_edge_s=flight,
        upload_coeff_edge_s_per_mb=upload_coeff,
        edge_flight=edge_flight,
        edge_upload_coeff=edge_upload_coeff,
        route_flight_s=route_flight,
        route_cmax_s=route_cmax,
        route_upload_coeff_by_node=route_upload_coeff,
        orders=orders,
        order_tuples=order_tuples,
        order_index=order_index,
        flight_reference_s=float(flight_reference),
        outage_reference_s=float(outage_reference),
    )


def _evaluate_candidate(
    problem: PrigaProblem,
    payloads: Iterable[float],
    variant: str,
) -> CandidateResult:
    payload = np.asarray(tuple(payloads), dtype=float)
    if payload.shape != (8,):
        raise ValueError(f"expected eight payloads, received {payload.shape}")
    if payload.sum() <= 0.0:
        raise ValueError("payload total must be positive")

    payload_edges = np.zeros_like(problem.edge_upload_coeff)
    payload_edges[:, 1:] = payload[problem.orders - 1]
    upload_edge = payload_edges * problem.edge_upload_coeff
    upload_time = np.sum(upload_edge, axis=1)
    flight_norm = problem.route_flight_s / problem.flight_reference_s
    outage_norm = problem.route_cmax_s / problem.outage_reference_s

    if variant == "current":
        upload_reference = float(payload.sum()) / 5.0
        time_term = flight_norm + upload_time / upload_reference
        upload_gap = np.zeros_like(flight_norm)
    elif variant == "fixed_uref_140":
        time_term = (
            flight_norm + upload_time / FIXED_UPLOAD_REFERENCE_S
        )
        upload_gap = np.zeros_like(flight_norm)
    elif variant == "shared_time":
        time_term = (
            problem.route_flight_s + upload_time
        ) / problem.flight_reference_s
        upload_gap = np.zeros_like(flight_norm)
    elif variant == "upload_gap":
        edge_gap = np.maximum(upload_edge - problem.edge_flight, 0.0)
        upload_gap = np.sum(edge_gap, axis=1)
        time_term = (
            problem.route_flight_s + upload_gap + upload_time
        ) / problem.flight_reference_s
    else:
        raise ValueError(f"unknown PRIGA objective variant: {variant}")

    costs = time_term + outage_norm
    return CandidateResult(
        variant=variant,
        payloads=payload,
        costs=costs,
        flight_norm=flight_norm,
        upload_time_s=upload_time,
        upload_gap_s=upload_gap,
        outage_norm=outage_norm,
        time_term=time_term,
    )


def _ranked_indices(costs: np.ndarray) -> np.ndarray:
    return np.argsort(costs, kind="mergesort")


def _top_entries(
    problem: PrigaProblem,
    result: CandidateResult,
    *,
    count: int = 10,
) -> list[dict]:
    ranked = _ranked_indices(result.costs)
    output = []
    for rank, index in enumerate(ranked[:count], start=1):
        output.append(
            {
                "rank": rank,
                "order": [int(v) for v in problem.orders[index]],
                "total": float(result.costs[index]),
                "to_best": float(
                    result.costs[index] - result.costs[ranked[0]]
                ),
                "flight_norm": float(result.flight_norm[index]),
                "upload_time_s": float(result.upload_time_s[index]),
                "upload_gap_s": float(result.upload_gap_s[index]),
                "time_term": float(result.time_term[index]),
                "outage_ref_s": float(
                    result.outage_norm[index] * problem.outage_reference_s
                ),
                "outage_norm": float(result.outage_norm[index]),
            }
        )
    return output


def _winner_and_margin(
    problem: PrigaProblem,
    result: CandidateResult,
) -> tuple[list[int], float, float]:
    ranked = _ranked_indices(result.costs)
    best = float(result.costs[ranked[0]])
    second = float(result.costs[ranked[1]])
    return (
        [int(v) for v in problem.orders[ranked[0]]],
        best,
        second - best,
    )


def _run_ga(
    problem: PrigaProblem,
    costs: np.ndarray,
    *,
    seed: int,
    population: int,
    generations: int,
) -> tuple[list[int], float]:
    lookup = {
        order: float(costs[index])
        for order, index in problem.order_index.items()
    }
    rng = np.random.default_rng(int(seed))
    nodes = list(range(1, 9))
    population_list = [
        list(rng.permutation(nodes)) for _ in range(int(population))
    ]
    best_order = list(population_list[0])
    best_cost = lookup[tuple(best_order)]
    for _ in range(int(generations)):
        ranked = sorted(
            population_list,
            key=lambda order: lookup[tuple(order)],
        )
        costs_ranked = [lookup[tuple(order)] for order in ranked]
        if costs_ranked[0] < best_cost:
            best_order = list(ranked[0])
            best_cost = float(costs_ranked[0])
        parent_count = max(
            2,
            int(round(len(ranked) * PROTOCOL.priga_parent_ratio)),
        )
        selection_costs = np.arange(1, len(ranked) + 1, dtype=float)
        parents = sequences._roulette_select(
            ranked,
            selection_costs,
            parent_count,
            rng,
        )
        next_population = [list(best_order)]
        while len(next_population) < len(population_list):
            parent_a = parents[int(rng.integers(parent_count))]
            parent_b = parents[int(rng.integers(parent_count))]
            child = sequences._two_point(parent_a, parent_b, rng)
            if rng.random() < PROTOCOL.priga_mutation_probability:
                sequences._segment_reverse(child, rng)
            next_population.append(child)
        population_list = next_population
    return [int(v) for v in best_order], float(best_cost)


def _write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            output = dict(row)
            for key, value in output.items():
                if isinstance(value, (list, tuple)):
                    output[key] = " ".join(str(item) for item in value)
            writer.writerow(output)


def _benchmark_orders() -> dict[str, dict[str, tuple[int, ...]]]:
    return {
        "low": {
            "PRIGA": (1, 8, 6, 5, 3, 2, 7, 4),
            "PRIGA_second": (1, 8, 6, 5, 4, 7, 2, 3),
            "Distance_TSP": (1, 2, 7, 3, 4, 5, 6, 8),
            "SA_D3QN": (1, 8, 6, 5, 2, 7, 3, 4),
            "EEGA_TD3": (2, 7, 3, 4, 5, 1, 6, 8),
            "MCO_A": (8, 6, 1, 2, 7, 3, 5, 4),
        },
        "medium": {
            "PRIGA": (1, 8, 6, 5, 3, 2, 7, 4),
            "PRIGA_second": (1, 8, 6, 5, 4, 7, 2, 3),
            "Distance_TSP": (1, 2, 7, 3, 4, 5, 6, 8),
            "SA_D3QN": (1, 8, 6, 5, 2, 7, 3, 4),
            "EEGA_TD3": (5, 4, 3, 7, 2, 1, 6, 8),
            "MCO_A": (8, 6, 2, 1, 7, 3, 5, 4),
        },
        "high": {
            "PRIGA": (1, 8, 6, 5, 3, 2, 7, 4),
            "PRIGA_second": (1, 8, 6, 5, 4, 7, 2, 3),
            "Distance_TSP": (1, 2, 7, 3, 4, 5, 6, 8),
            "SA_D3QN": (1, 8, 6, 5, 2, 7, 3, 4),
            "EEGA_TD3": (5, 4, 3, 7, 2, 1, 6, 8),
            "MCO_A": (7, 2, 1, 8, 6, 5, 3, 4),
        },
    }


def _official_diagnostics(
    problem: PrigaProblem,
) -> tuple[dict, list[dict], list[dict], list[dict], list[dict]]:
    summary: dict[str, dict] = {}
    top_rows: list[dict] = []
    benchmark_rows: list[dict] = []
    ga_rows: list[dict] = []
    component_rows: list[dict] = []
    benchmarks = _benchmark_orders()
    for level in LEVELS:
        payload = _payloads(level)
        summary[level] = {}
        production_order, production_meta = sequences.solve_final_priga(
            level,
            seed=PROTOCOL.training_seed,
        )
        for variant in VARIANTS:
            result = _evaluate_candidate(problem, payload, variant)
            ranked = _ranked_indices(result.costs)
            rank_by_index = np.empty_like(ranked)
            rank_by_index[ranked] = np.arange(1, len(ranked) + 1)
            winner = problem.order_tuples[int(ranked[0])]
            best = float(result.costs[ranked[0]])
            second = float(result.costs[ranked[1]])
            tie_count = int(
                np.sum(np.abs(result.costs - best) <= EXACT_TOLERANCE)
            )
            exact = _top_entries(problem, result, count=10)
            summary[level][variant] = {
                "best_order": [int(v) for v in winner],
                "best_cost": best,
                "second_order": [
                    int(v) for v in problem.orders[ranked[1]]
                ],
                "second_cost": second,
                "gap_to_second": second - best,
                "tie_count": tie_count,
            }
            for row in exact:
                top_rows.append(
                    {
                        "level": level,
                        "variant": variant,
                        **row,
                    }
                )
            if variant == "upload_gap":
                production_index = problem.order_index[
                    tuple(production_order)
                ]
                production_cost = float(
                    sequences._priga_objective(
                        production_order,
                        sequences._weighted_matrices(level)[2],
                        sequences._weighted_matrices(level)[1],
                    )
                )
                summary[level][variant]["production_ga_order"] = [
                    int(v) for v in production_order
                ]
                summary[level][variant]["production_ga_cost"] = (
                    production_cost
                )
                summary[level][variant][
                    "production_ga_matches_exact"
                ] = (
                    tuple(production_order) == winner
                    and abs(production_cost - best) <= 1e-10
                )
                if abs(production_cost - result.costs[production_index]) > 1e-10:
                    raise AssertionError(
                        f"diagnostic objective does not reproduce production "
                        f"PRIGA for {level}"
                    )

            for name, order in benchmarks[level].items():
                index = problem.order_index[order]
                cost = float(result.costs[index])
                benchmark_rows.append(
                    {
                        "level": level,
                        "variant": variant,
                        "benchmark": name,
                        "order": list(order),
                        "rank": int(rank_by_index[index]),
                        "total": cost,
                        "to_best": cost - best,
                        "flight_norm": float(result.flight_norm[index]),
                        "upload_time_s": float(result.upload_time_s[index]),
                        "upload_gap_s": float(result.upload_gap_s[index]),
                        "time_term": float(result.time_term[index]),
                        "outage_ref_s": float(
                            result.outage_norm[index]
                            * problem.outage_reference_s
                        ),
                        "outage_norm": float(result.outage_norm[index]),
                    }
                )

            ga_checks = [
                (50, 500, GA_SEEDS),
                (50, 1000, (1,)),
                (50, 2000, (1,)),
                (100, 1000, (1,)),
                (100, 2000, (1,)),
            ]
            for population, generations, seeds in ga_checks:
                for seed in seeds:
                    returned_order, returned_cost = _run_ga(
                        problem,
                        result.costs,
                        seed=seed,
                        population=population,
                        generations=generations,
                    )
                    ga_rows.append(
                        {
                            "level": level,
                            "variant": variant,
                            "seed": seed,
                            "population": population,
                            "generations": generations,
                            "returned_order": returned_order,
                            "returned_cost": returned_cost,
                            "exact_order": list(winner),
                            "exact_cost": best,
                            "matches_global_optimum": (
                                tuple(returned_order) == winner
                            ),
                            "optimality_gap": returned_cost - best,
                        }
                    )
        for variant in VARIANTS:
            row = {
                "level": level,
                "variant": variant,
                **summary[level][variant],
            }
            component_rows.append(row)
    return summary, top_rows, benchmark_rows, ga_rows, component_rows


def _scale_sweep(problem: PrigaProblem) -> tuple[list[dict], list[dict]]:
    multipliers = np.unique(
        np.r_[
            np.geomspace(0.1, 100.0, 61),
            np.arange(1.0, 6.25, 0.25),
        ]
    )
    rows: list[dict] = []
    transitions: list[dict] = []
    for level in LEVELS:
        base_payload = _payloads(level)
        for variant in VARIANTS:
            previous_winner: list[int] | None = None
            previous_multiplier: float | None = None
            for multiplier in multipliers:
                result = _evaluate_candidate(
                    problem,
                    base_payload * float(multiplier),
                    variant,
                )
                winner, best, margin = _winner_and_margin(problem, result)
                row = {
                    "base_level": level,
                    "variant": variant,
                    "multiplier": float(multiplier),
                    "total_payload_mb": float(
                        base_payload.sum() * multiplier
                    ),
                    "best_order": winner,
                    "best_cost": best,
                    "gap_to_second": margin,
                }
                rows.append(row)
                if (
                    previous_winner is not None
                    and winner != previous_winner
                ):
                    transitions.append(
                        {
                            "base_level": level,
                            "variant": variant,
                            "from_multiplier": previous_multiplier,
                            "to_multiplier": float(multiplier),
                            "from_order": previous_winner,
                            "to_order": winner,
                        }
                    )
                previous_winner = winner
                previous_multiplier = float(multiplier)
    for transition in transitions:
        level = transition["base_level"]
        variant = transition["variant"]
        low = float(transition["from_multiplier"])
        high = float(transition["to_multiplier"])
        from_order = tuple(transition["from_order"])
        for _ in range(50):
            middle = 0.5 * (low + high)
            result = _evaluate_candidate(
                problem,
                _payloads(level) * middle,
                variant,
            )
            winner, _, _ = _winner_and_margin(problem, result)
            if tuple(winner) == from_order:
                low = middle
            else:
                high = middle
        transition["critical_multiplier"] = 0.5 * (low + high)
    return rows, transitions


def _hotspot_profiles() -> list[tuple[str, np.ndarray]]:
    uniform = np.asarray(
        [87, 88, 87, 88, 87, 88, 87, 88],
        dtype=float,
    )
    profiles = [
        (
            "hot_3_7_8",
            np.asarray([20, 20, 190, 20, 20, 20, 290, 120], dtype=float),
        ),
        (
            "hot_1_3",
            np.asarray([310, 20, 270, 20, 20, 20, 20, 20], dtype=float),
        ),
    ]
    hot_multiset = np.asarray(
        [180, 160, 120, 80, 60, 40, 35, 25],
        dtype=float,
    )
    rng = np.random.default_rng(2026)
    seen = set()
    while len(profiles) < 10:
        candidate = tuple(int(v) for v in rng.permutation(hot_multiset))
        if candidate in seen:
            continue
        seen.add(candidate)
        profiles.append(
            (
                f"hot_random_{len(profiles) - 1}",
                np.asarray(candidate, dtype=float),
            )
        )
    return [(f"uniform_700", uniform), *profiles]


def _hotspot_sweep(problem: PrigaProblem) -> tuple[list[dict], list[dict]]:
    profiles = _hotspot_profiles()
    uniform = profiles[0][1]
    alphas = np.linspace(0.0, 1.0, 11)
    rows: list[dict] = []
    transitions: list[dict] = []
    for profile_name, hotspot in profiles[1:]:
        for variant in VARIANTS:
            previous_winner: list[int] | None = None
            previous_alpha: float | None = None
            for alpha in alphas:
                payload = (1.0 - alpha) * uniform + alpha * hotspot
                result = _evaluate_candidate(problem, payload, variant)
                winner, best, margin = _winner_and_margin(problem, result)
                rows.append(
                    {
                        "profile": profile_name,
                        "variant": variant,
                        "alpha": float(alpha),
                        "payloads_mb": [float(v) for v in payload],
                        "best_order": winner,
                        "best_cost": best,
                        "gap_to_second": margin,
                    }
                )
                if (
                    previous_winner is not None
                    and winner != previous_winner
                ):
                    transitions.append(
                        {
                            "profile": profile_name,
                            "variant": variant,
                            "from_alpha": previous_alpha,
                            "to_alpha": float(alpha),
                            "from_order": previous_winner,
                            "to_order": winner,
                        }
                    )
                previous_winner = winner
                previous_alpha = float(alpha)
    for transition in transitions:
        profile_name = transition["profile"]
        hotspot = next(
            payload
            for name, payload in profiles
            if name == profile_name
        )
        variant = transition["variant"]
        low = float(transition["from_alpha"])
        high = float(transition["to_alpha"])
        from_order = tuple(transition["from_order"])
        for _ in range(50):
            middle = 0.5 * (low + high)
            payload = (1.0 - middle) * uniform + middle * hotspot
            result = _evaluate_candidate(problem, payload, variant)
            winner, _, _ = _winner_and_margin(problem, result)
            if tuple(winner) == from_order:
                low = middle
            else:
                high = middle
        transition["critical_alpha"] = 0.5 * (low + high)
    return rows, transitions


def _representative_profile_rows(problem: PrigaProblem) -> list[dict]:
    rows = []
    profiles = (
        (
            "representative_medium_700",
            REPRESENTATIVE_MEDIUM_700_MB,
        ),
        (
            "representative_high_1000",
            REPRESENTATIVE_HIGH_1000_MB,
        ),
    )
    for profile_name, payloads in profiles:
        for variant in VARIANTS:
            result = _evaluate_candidate(
                problem,
                payloads,
                variant,
            )
            winner, best, margin = _winner_and_margin(problem, result)
            second_index = int(_ranked_indices(result.costs)[1])
            rows.append(
                {
                    "profile": profile_name,
                    "variant": variant,
                    "payloads_mb": payloads.tolist(),
                    "best_order": winner,
                    "best_cost": best,
                    "second_order": [
                        int(v)
                        for v in problem.orders[second_index]
                    ],
                    "gap_to_second": margin,
                }
            )
    return rows


def _spatial_pair_swap_rows(problem: PrigaProblem) -> list[dict]:
    rows = []
    profiles = (
        ("representative_medium_700", REPRESENTATIVE_MEDIUM_700_MB),
        ("representative_high_1000", REPRESENTATIVE_HIGH_1000_MB),
    )
    for profile_name, base_payload in profiles:
        for first, second in itertools.combinations(range(8), 2):
            payloads = base_payload.copy()
            payloads[[first, second]] = payloads[[second, first]]
            for variant in VARIANTS:
                result = _evaluate_candidate(
                    problem,
                    payloads,
                    variant,
                )
                winner, best, margin = _winner_and_margin(problem, result)
                ranked = _ranked_indices(result.costs)
                rows.append(
                    {
                        "profile": profile_name,
                        "swap_points": [first + 1, second + 1],
                        "payloads_mb": payloads.tolist(),
                        "variant": variant,
                        "best_order": winner,
                        "second_order": [
                            int(v)
                            for v in problem.orders[ranked[1]]
                        ],
                        "best_cost": best,
                        "gap_to_second": margin,
                    }
                )
    return rows


def _proxy_actual_rows(
    problem: PrigaProblem,
    benchmark_rows: list[dict],
) -> tuple[list[dict], list[dict]]:
    if not E2_WEIGHTED_SUMMARY.is_file():
        return [], []
    payload = json.loads(E2_WEIGHTED_SUMMARY.read_text(encoding="utf-8"))
    records = payload.get("records", [])
    proxy_by_key = {
        (
            row["level"],
            row["variant"],
            tuple(row["order"]),
        ): row
        for row in benchmark_rows
    }
    order_names = {
        "PRIGA": "PRIGA",
        "EEGA-TD3": "EEGA_TD3",
        "SA-D3QN": "SA_D3QN",
        "CAPUD (G2A-aware TSP)": "Distance_TSP",
        "MCO-A*": "MCO_A",
    }
    rows: list[dict] = []
    correlations: list[dict] = []
    for record in records:
        level = str(record["level"])
        display = str(record["method"])
        benchmark_name = order_names.get(display)
        order = tuple(int(v) for v in record["inspection_order"])
        if benchmark_name is None:
            continue
        actual_j = (
            float(record["weighted_task_time_s"])
            + float(record["weighted_transmission_delay_s"])
        )
        for variant in VARIANTS:
            proxy = proxy_by_key[
                (level, variant, order)
            ]
            rows.append(
                {
                    "level": level,
                    "variant": variant,
                    "source_method": display,
                    "benchmark": benchmark_name,
                    "order": list(order),
                    "proxy_rank": proxy["rank"],
                    "proxy_total": proxy["total"],
                    "actual_T": record["weighted_task_time_s"],
                    "actual_tau": record[
                        "weighted_transmission_delay_s"
                    ],
                    "actual_T_plus_tau": actual_j,
                    "actual_outage_peak_s": record[
                        "weighted_max_contiguous_outage_s"
                    ],
                    "actual_mission_complete": bool(
                        record["weighted_mission_complete"]
                    ),
                    "actual_qos_feasible": bool(
                        record["weighted_qos_feasible"]
                    ),
                    "actual_uploaded_mb": record["weighted_uploaded_mb"],
                    "actual_visited_points": record[
                        "weighted_visited_inspection_points"
                    ],
                }
            )
    for level in LEVELS:
        for variant in VARIANTS:
            subset = [
                row
                for row in rows
                if row["level"] == level
                and row["variant"] == variant
                and row["actual_mission_complete"]
            ]
            if len(subset) < 2:
                continue
            proxy_values = [row["proxy_total"] for row in subset]
            actual_values = [row["actual_T_plus_tau"] for row in subset]
            correlation = spearmanr(proxy_values, actual_values)
            feasible_subset = [
                row for row in subset if row["actual_qos_feasible"]
            ]
            if len(feasible_subset) >= 2:
                feasible_correlation = spearmanr(
                    [row["proxy_total"] for row in feasible_subset],
                    [row["actual_T_plus_tau"] for row in feasible_subset],
                ).statistic
            else:
                feasible_correlation = None
            correlations.append(
                {
                    "level": level,
                    "variant": variant,
                    "completed_count": len(subset),
                    "feasible_count": len(feasible_subset),
                    "spearman_completed": float(correlation.statistic),
                    "spearman_p_value": float(correlation.pvalue),
                    "spearman_feasible_only": (
                        float(feasible_correlation)
                        if feasible_correlation is not None
                        and np.isfinite(feasible_correlation)
                        else None
                    ),
                }
            )
    return rows, correlations


def main() -> None:
    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    problem = _build_problem()
    (
        official_summary,
        top_rows,
        benchmark_rows,
        ga_rows,
        component_rows,
    ) = _official_diagnostics(problem)
    scale_rows, scale_transitions = _scale_sweep(problem)
    hotspot_rows, hotspot_transitions = _hotspot_sweep(problem)
    representative_rows = _representative_profile_rows(problem)
    pair_swap_rows = _spatial_pair_swap_rows(problem)
    proxy_rows, correlations = _proxy_actual_rows(
        problem,
        benchmark_rows,
    )

    _write_json(
        OUTPUT_ROOT / "summary.json",
        {
            "schema_version": 1,
            "diagnostic_only": True,
            "production_configuration_modified_by_this_script": False,
            "production_priga_objective_variant": "upload_gap",
            "protocol_version": PROTOCOL.version,
            "objective_formulas": {
                "current": (
                    "T_ij/T_ref + tau_ij/(sum(I)/5)"
                ),
                "fixed_uref_140": (
                    "T_ij/T_ref + tau_ij/140"
                ),
                "shared_time": (
                    "(T_ij + tau_ij)/T_ref"
                ),
                "upload_gap": (
                    "(max(T_ij,tau_ij) + tau_ij)/T_ref"
                ),
            },
            "route_outage_term": (
                "one route-level probability-weighted contiguous peak / 5 s; "
                "never a sum of per-edge peaks"
            ),
            "flight_reference_s": problem.flight_reference_s,
            "outage_reference_s": problem.outage_reference_s,
            "fixed_upload_reference_s": FIXED_UPLOAD_REFERENCE_S,
            "official_summary": official_summary,
            "scale_transitions": scale_transitions,
            "hotspot_transitions": hotspot_transitions,
            "representative_profiles": representative_rows,
            "proxy_actual_correlations": correlations,
            "spatial_pair_swap_summary": {
                profile: {
                    variant: sum(
                        1
                        for row in pair_swap_rows
                        if row["profile"] == profile
                        and row["variant"] == variant
                        and row["best_order"]
                        == [1, 8, 6, 5, 3, 2, 7, 4]
                    )
                    for variant in VARIANTS
                }
                for profile in (
                    "representative_medium_700",
                    "representative_high_1000",
                )
            },
        },
    )
    _write_csv(OUTPUT_ROOT / "official_summary.csv", component_rows)
    _write_csv(OUTPUT_ROOT / "official_top10.csv", top_rows)
    _write_csv(OUTPUT_ROOT / "benchmark_ranks.csv", benchmark_rows)
    _write_csv(OUTPUT_ROOT / "ga_robustness.csv", ga_rows)
    _write_csv(OUTPUT_ROOT / "scale_sweep.csv", scale_rows)
    _write_csv(
        OUTPUT_ROOT / "scale_transitions.csv",
        scale_transitions,
    )
    _write_csv(OUTPUT_ROOT / "hotspot_sweep.csv", hotspot_rows)
    _write_csv(
        OUTPUT_ROOT / "hotspot_transitions.csv",
        hotspot_transitions,
    )
    _write_csv(
        OUTPUT_ROOT / "representative_profiles.csv",
        representative_rows,
    )
    _write_csv(
        OUTPUT_ROOT / "spatial_pair_swaps.csv",
        pair_swap_rows,
    )
    _write_csv(OUTPUT_ROOT / "proxy_actual_orders.csv", proxy_rows)
    _write_csv(
        OUTPUT_ROOT / "proxy_actual_correlations.csv",
        correlations,
    )
    print(OUTPUT_ROOT)
    print(json.dumps(official_summary, indent=2))


if __name__ == "__main__":
    main()
