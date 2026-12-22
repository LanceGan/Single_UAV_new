"""Inspection-order algorithms for the frozen eight-point final protocol."""

from __future__ import annotations

import itertools
import math
from functools import lru_cache
from pathlib import Path

import numpy as np

from evaluation_protocol import (
    CONTIGUOUS_OUTAGE_MODE,
    update_probability_weighted_contiguous_outage,
)
from journal.final_radio_maps import FinalRadioMaps
from sequence_optimizers import (
    distance_matrix_m,
    distance_sa_order,
    eeap_pso_order,
    eega_order,
    g2a_cost_matrix_s,
    g2a_reciprocal_rate,
    sa_order,
    service_sa_order,
    yang_order,
)
from simulation_protocol import PROTOCOL


ROOT = Path(__file__).resolve().parent
SPEED_MPS = PROTOCOL.speed_max_mps
PRIGA_OBJECTIVE_VARIANT = "upload_gap_unified_time_v1"
PRIGA_SEGMENT_TIME_WEIGHT = 1.0
PRIGA_UPLOAD_DELAY_WEIGHT = 1.0
PRIGA_CONTIGUOUS_OUTAGE_WEIGHT = 1.0
PRIGA_UPLOAD_REFERENCE_MBPS = 5.0


def final_nodes_km() -> np.ndarray:
    nodes_m = np.vstack(
        (
            np.asarray(PROTOCOL.start_xy_m, dtype=float),
            np.asarray(PROTOCOL.inspection_xy_m, dtype=float),
            np.asarray(PROTOCOL.end_xy_m, dtype=float),
        )
    )
    return nodes_m / 1000.0


class FinalMapAdapterKm:
    """Expose the final maps with the historical kilometre-query signature."""

    def __init__(self, maps: FinalRadioMaps | None = None):
        self.maps = FinalRadioMaps(PROTOCOL.map_directory) if maps is None else maps

    @staticmethod
    def _metres(point) -> np.ndarray:
        return np.asarray(point, dtype=float).reshape(-1)[:2] * 1000.0

    def g2a_outage_probability(self, point) -> float:
        return self.maps.g2a_probability(self._metres(point))

    def g2a_snr_db(self, point) -> float:
        return self.maps.g2a_sinr_db(self._metres(point))

    def a2g_snr_db(self, point) -> float:
        return self.maps.a2g_mean_snr_db(self._metres(point))


def _payloads(payloads_or_level) -> tuple[str, np.ndarray]:
    if isinstance(payloads_or_level, str):
        level = payloads_or_level.lower()
        return level, PROTOCOL.payloads(level)
    return "custom", np.asarray(payloads_or_level, dtype=float)


def _path_cost(matrix, order) -> float:
    route = (0, *map(int, order), matrix.shape[0] - 1)
    return float(sum(matrix[source, target] for source, target in zip(route, route[1:])))


def _priga_reference_scales(payloads) -> tuple[float, float, float]:
    nodes = final_nodes_km()
    distances = distance_matrix_m(nodes)
    inner = tuple(range(1, 9))
    distance_tsp = min(
        itertools.permutations(inner),
        key=lambda order: _path_cost(distances, order),
    )
    flight_reference_s = _path_cost(distances, distance_tsp) / SPEED_MPS
    upload_reference_s = float(np.sum(payloads)) / PRIGA_UPLOAD_REFERENCE_MBPS
    outage_reference_s = float(PROTOCOL.outage_budget_s)
    if min(flight_reference_s, upload_reference_s, outage_reference_s) <= 0.0:
        raise ValueError("PRIGA normalization references must be positive")
    return flight_reference_s, upload_reference_s, outage_reference_s


def _sample_edge_features(
    maps: FinalRadioMaps,
    nodes_m: np.ndarray,
    sample_spacing_m: float = 2.0,
) -> dict[str, np.ndarray]:
    count = len(nodes_m)
    distance = np.zeros((count, count), dtype=float)
    mean_rate = np.zeros((count, count), dtype=float)
    outage_risk = np.zeros((count, count), dtype=float)
    outage_peak = np.zeros((count, count), dtype=float)
    outage_step_count = np.zeros((count, count), dtype=int)
    outage_first_run = np.zeros((count, count), dtype=int)
    outage_last_run = np.zeros((count, count), dtype=int)
    outage_max_run = np.zeros((count, count), dtype=int)
    outage_weighted_prefix = np.zeros((count, count), dtype=float)
    outage_weighted_suffix = np.zeros((count, count), dtype=float)
    outage_weighted_peak = np.zeros((count, count), dtype=float)
    outage_weighted_all = np.zeros((count, count), dtype=bool)
    for source in range(count):
        for target in range(count):
            if source == target:
                continue
            start, end = nodes_m[source], nodes_m[target]
            distance[source, target] = float(np.linalg.norm(end - start))
            samples = max(
                2,
                int(math.ceil(distance[source, target] / sample_spacing_m)) + 1,
            )
            points = np.linspace(start, end, samples)
            rates = np.asarray(
                [maps.a2g_nominal_rate_mb_s(point) for point in points[1:]],
                dtype=float,
            )
            probabilities = np.asarray(
                [maps.g2a_probability(point) for point in points],
                dtype=float,
            )
            sampled_probabilities = probabilities[1:]
            outage_mask = sampled_probabilities >= PROTOCOL.outage_probability_threshold
            run_lengths = []
            current_run = 0
            for is_outage in outage_mask:
                if is_outage:
                    current_run += 1
                elif current_run:
                    run_lengths.append(current_run)
                    current_run = 0
            if current_run:
                run_lengths.append(current_run)

            max_run = max(run_lengths, default=0)
            step_count = int(outage_mask.size)
            slot_s = distance[source, target] / (SPEED_MPS * step_count)
            weighted_runs = []
            weighted_run = 0.0
            weighted_current = 0.0
            weighted_peak = 0.0
            for probability, is_outage in zip(
                sampled_probabilities,
                outage_mask,
            ):
                weighted_current = (
                    update_probability_weighted_contiguous_outage(
                        weighted_current,
                        probability,
                        slot_s,
                        PROTOCOL.outage_probability_threshold,
                    )
                )
                weighted_peak = max(weighted_peak, weighted_current)
                if is_outage:
                    weighted_run += float(probability) * slot_s
                elif weighted_run:
                    weighted_runs.append(weighted_run)
                    weighted_run = 0.0
            if weighted_run:
                weighted_runs.append(weighted_run)
            first_run = (
                int(run_lengths[0])
                if outage_mask.size and outage_mask[0]
                else 0
            )
            last_run = (
                int(run_lengths[-1])
                if outage_mask.size and outage_mask[-1]
                else 0
            )
            mean_rate[source, target] = max(float(np.mean(rates)), 1e-12)
            outage_risk[source, target] = float(
                int(np.sum(outage_mask)) * PROTOCOL.delta_t_s
            )
            outage_peak[source, target] = (
                max_run * PROTOCOL.delta_t_s
            )
            outage_step_count[source, target] = step_count
            outage_first_run[source, target] = first_run
            outage_last_run[source, target] = last_run
            outage_max_run[source, target] = max_run
            outage_weighted_prefix[source, target] = (
                weighted_runs[0]
                if outage_mask.size and outage_mask[0]
                else 0.0
            )
            outage_weighted_suffix[source, target] = (
                weighted_runs[-1]
                if outage_mask.size and outage_mask[-1]
                else 0.0
            )
            outage_weighted_peak[source, target] = weighted_peak
            outage_weighted_all[source, target] = bool(
                outage_mask.size and outage_mask.all()
            )
    return {
        "distance_m": distance,
        "mean_rate_mb_s": mean_rate,
        "outage_risk_s": outage_risk,
        "outage_peak_s": outage_peak,
        "outage_step_count": outage_step_count,
        "outage_first_run_steps": outage_first_run,
        "outage_last_run_steps": outage_last_run,
        "outage_max_run_steps": outage_max_run,
        "outage_weighted_prefix_s": outage_weighted_prefix,
        "outage_weighted_suffix_s": outage_weighted_suffix,
        "outage_weighted_peak_s": outage_weighted_peak,
        "outage_weighted_all": outage_weighted_all,
    }


def _route_contiguous_outage_s(order, features) -> float:
    """Maximum probability-weighted outage episode on the reference route."""
    count = features["outage_step_count"].shape[0]
    route = (0, *map(int, order), count - 1)
    current = 0.0
    peak = 0.0
    for source, target in zip(route, route[1:]):
        if not int(features["outage_step_count"][source, target]):
            continue
        if bool(features["outage_weighted_all"][source, target]):
            current += float(
                features["outage_weighted_suffix_s"][source, target]
            )
            peak = max(peak, current)
            continue
        peak = max(
            peak,
            current
            + float(features["outage_weighted_prefix_s"][source, target]),
            float(features["outage_weighted_peak_s"][source, target]),
        )
        current = float(
            features["outage_weighted_suffix_s"][source, target]
        )
    return float(peak)


def _priga_objective(order, base_matrix, features) -> float:
    return float(
        _path_cost(base_matrix, order)
        + PRIGA_CONTIGUOUS_OUTAGE_WEIGHT
        * _route_contiguous_outage_s(order, features)
        / features["priga_outage_reference_s"]
    )


def _weighted_matrices_from_payloads(payloads):
    payloads = np.asarray(payloads, dtype=float)
    nodes_m = final_nodes_km() * 1000.0
    maps = FinalRadioMaps(PROTOCOL.map_directory)
    features = _sample_edge_features(maps, nodes_m)
    node_payloads = np.concatenate(([0.0], payloads, [0.0]))
    flight = features["distance_m"] / SPEED_MPS
    upload = node_payloads[:, None] / np.maximum(
        features["mean_rate_mb_s"], 1e-12
    )
    flight_reference_s, legacy_upload_reference_s, outage_reference_s = (
        _priga_reference_scales(payloads)
    )
    upload_gap = np.maximum(upload - flight, 0.0)
    segment_execution_time = np.maximum(flight, upload)
    priga = (
        PRIGA_SEGMENT_TIME_WEIGHT * segment_execution_time
        + PRIGA_UPLOAD_DELAY_WEIGHT * upload
    ) / flight_reference_s
    features["priga_segment_execution_time_s"] = (
        segment_execution_time
    )
    features["priga_upload_gap_s"] = upload_gap
    features["priga_flight_proxy_s"] = flight
    features["priga_upload_delay_s"] = upload
    features["priga_flight_reference_s"] = flight_reference_s
    features["priga_legacy_upload_reference_s"] = (
        legacy_upload_reference_s
    )
    features["priga_outage_reference_s"] = outage_reference_s
    communication = upload + features["outage_risk_s"] + 1e-6 * flight
    weighted = flight + upload + 0.5 * features["outage_risk_s"]
    np.fill_diagonal(priga, 0.0)
    np.fill_diagonal(communication, 0.0)
    np.fill_diagonal(weighted, 0.0)
    return payloads, features, priga, communication, weighted


@lru_cache(maxsize=3)
def _weighted_matrices(level: str):
    _, payloads = _payloads(level)
    return _weighted_matrices_from_payloads(payloads)


def _roulette_select(ranked, costs, count, rng):
    inverse = 1.0 / np.maximum(np.asarray(costs, dtype=float), 1e-12)
    probability = inverse / inverse.sum()
    indices = rng.choice(len(ranked), size=count, replace=False, p=probability)
    return [list(ranked[int(index)]) for index in indices]


def _two_point(parent_a, parent_b, rng):
    first, second = sorted(rng.choice(len(parent_a), 2, replace=False))
    child = [None] * len(parent_a)
    child[first:second + 1] = parent_a[first:second + 1]
    fill = [node for node in parent_b if node not in child]
    for index in range(len(child)):
        if child[index] is None:
            child[index] = fill.pop(0)
    return [int(node) for node in child]


def _segment_reverse(order, rng):
    first, second = sorted(rng.choice(len(order), 2, replace=False))
    order[first:second + 1] = reversed(order[first:second + 1])


def solve_final_priga(
    level_or_payloads="low",
    *,
    seed=PROTOCOL.training_seed,
    population=PROTOCOL.priga_population,
    generations=PROTOCOL.priga_generations,
):
    """Pure best-so-far PRIGA; no exact-enumeration fallback is ever used."""
    level, payloads = _payloads(level_or_payloads)
    if level == "custom":
        _, features, base_matrix, _, _ = _weighted_matrices_from_payloads(
            payloads
        )
    else:
        _, features, base_matrix, _, _ = _weighted_matrices(level)
    rng = np.random.default_rng(int(seed))
    nodes = list(range(1, 9))
    population_list = [list(rng.permutation(nodes)) for _ in range(int(population))]
    best_order = list(population_list[0])
    best_cost = _priga_objective(best_order, base_matrix, features)
    history = []
    for generation in range(1, int(generations) + 1):
        ranked = sorted(
            population_list,
            key=lambda order: _priga_objective(
                order,
                base_matrix,
                features,
            ),
        )
        costs = [
            _priga_objective(order, base_matrix, features)
            for order in ranked
        ]
        if costs[0] < best_cost:
            best_order, best_cost = list(ranked[0]), float(costs[0])
        parent_count = max(2, int(round(len(ranked) * PROTOCOL.priga_parent_ratio)))
        # Cost values are in hundreds of seconds. Inverse raw-cost roulette is
        # nearly uniform at this scale, so use deterministic rank pressure.
        selection_costs = np.arange(1, len(ranked) + 1, dtype=float)
        parents = _roulette_select(
            ranked,
            selection_costs,
            parent_count,
            rng,
        )
        next_population = [list(best_order)]
        while len(next_population) < len(population_list):
            parent_a = parents[int(rng.integers(parent_count))]
            parent_b = parents[int(rng.integers(parent_count))]
            child = _two_point(parent_a, parent_b, rng)
            if rng.random() < PROTOCOL.priga_mutation_probability:
                _segment_reverse(child, rng)
            next_population.append(child)
        population_list = next_population
        if generation == 1 or generation % 25 == 0 or generation == generations:
            history.append(
                {"generation": generation, "best_cost": float(best_cost)}
            )
    base_cost = _path_cost(base_matrix, best_order)
    route_flight_s = _path_cost(
        features["priga_flight_proxy_s"],
        best_order,
    )
    route_upload_s = _path_cost(
        features["priga_upload_delay_s"],
        best_order,
    )
    route_upload_gap_s = _path_cost(
        features["priga_upload_gap_s"],
        best_order,
    )
    route_segment_execution_s = _path_cost(
        features["priga_segment_execution_time_s"],
        best_order,
    )
    route_cmax = _route_contiguous_outage_s(best_order, features)
    return [int(node) for node in best_order], {
        "method": "PRIGA (pure GA, best-so-far)",
        "objective_variant": PRIGA_OBJECTIVE_VARIANT,
        "seed": int(seed),
        "population": int(population),
        "generations": int(generations),
        "parent_ratio": PROTOCOL.priga_parent_ratio,
        "mutation_probability": PROTOCOL.priga_mutation_probability,
        "selection": "rank-based roulette",
        "crossover": "two-point permutation",
        "mutation": "segment reversal",
        "formula": (
            "(max(flight_time, upload_delay) + upload_delay) / "
            "distance-TSP reference time + "
            "full-route maximum probability-weighted contiguous G2A outage / "
            "outage budget"
        ),
        "contiguous_outage_mode": CONTIGUOUS_OUTAGE_MODE,
        "qos_enforced_by": (
            "trajectory evaluation on the complete executed mission"
        ),
        "best_cost": float(best_cost),
        "normalized_flight_upload_proxy": float(base_cost),
        "normalized_segment_time_proxy": float(base_cost),
        "route_flight_proxy_s": float(route_flight_s),
        "route_upload_delay_proxy_s": float(route_upload_s),
        "route_upload_gap_proxy_s": float(route_upload_gap_s),
        "route_segment_execution_proxy_s": float(
            route_segment_execution_s
        ),
        "route_contiguous_outage_proxy_s": float(route_cmax),
        "segment_time_weight": float(PRIGA_SEGMENT_TIME_WEIGHT),
        "upload_delay_weight": float(PRIGA_UPLOAD_DELAY_WEIGHT),
        "contiguous_outage_weight": float(
            PRIGA_CONTIGUOUS_OUTAGE_WEIGHT
        ),
        "flight_reference_s": float(
            features["priga_flight_reference_s"]
        ),
        "legacy_upload_reference_s": float(
            features["priga_legacy_upload_reference_s"]
        ),
        "legacy_upload_reference_used_in_objective": False,
        "outage_reference_s": float(
            features["priga_outage_reference_s"]
        ),
        "cumulative_outage_used_in_p1": False,
        "exact_fallback_used": False,
        "uses_g2a": True,
        "uses_a2g": True,
        "uses_payloads": True,
        "history": history,
    }


def distance_tsp_final(level_or_payloads="low", *, seed=None, **_):
    nodes = final_nodes_km()
    matrix = distance_matrix_m(nodes)
    inner = tuple(range(1, 9))
    order = min(itertools.permutations(inner), key=lambda candidate: _path_cost(matrix, candidate))
    return list(order), {
        "method": "exact Distance-TSP",
        "distance_m": _path_cost(matrix, order),
        "uses_g2a": False,
        "uses_a2g": False,
        "uses_payloads": False,
        "exact": True,
    }


def g2a_aware_tsp_final(level_or_payloads="low", *, seed=None, **_):
    level, payloads = _payloads(level_or_payloads)
    nodes = final_nodes_km()
    maps = FinalMapAdapterKm()
    flight_and_outage = g2a_cost_matrix_s(
        nodes,
        maps=maps,
        outage_probability_threshold=PROTOCOL.outage_probability_threshold,
        speed_mps=PROTOCOL.speed_max_mps,
    )
    rate = np.ones_like(flight_and_outage)
    for source in range(len(nodes)):
        for target in range(len(nodes)):
            if source != target:
                rate[source, target] = g2a_reciprocal_rate(
                    nodes[source],
                    nodes[target],
                    maps,
                )
    node_payloads = np.concatenate(([0.0], payloads, [0.0]))
    cost = (
        flight_and_outage
        + node_payloads[:, None] / np.maximum(rate, 1e-12)
    )
    np.fill_diagonal(cost, 0.0)
    inner = tuple(range(1, 9))
    order = min(
        itertools.permutations(inner),
        key=lambda candidate: _path_cost(cost, candidate),
    )
    return list(order), {
        "method": "exact G2A-aware TSP",
        "level": level,
        "uses_g2a": True,
        "uses_a2g": False,
        "uses_payloads": True,
        "objective_s": _path_cost(cost, order),
        "formula": (
            "G2A flight + G2A outage exposure + "
            "departure payload / G2A reciprocity rate"
        ),
        "exact": True,
    }


def communication_tsp_final(level_or_payloads="low", *, seed=None, **_):
    level, _ = _payloads(level_or_payloads)
    _, features, _, matrix, _ = _weighted_matrices(level)
    order = min(
        itertools.permutations(range(1, 9)),
        key=lambda candidate: _path_cost(matrix, candidate),
    )
    return list(order), {
        "method": "exact Communication-oriented TSP",
        "objective": _path_cost(matrix, order),
        "uses_g2a": True,
        "uses_a2g": True,
        "uses_payloads": True,
        "formula": "payload/A2G_mean_rate + G2A_outage_risk + tiny flight tie-break",
        "exact": True,
        "mean_rate_mb_s": float(features["mean_rate_mb_s"][features["mean_rate_mb_s"] > 0].mean()),
    }


def weighted_tsp_final(level_or_payloads="low", *, seed=None, **_):
    level, _ = _payloads(level_or_payloads)
    _, _, _, _, matrix = _weighted_matrices(level)
    order = min(
        itertools.permutations(range(1, 9)),
        key=lambda candidate: _path_cost(matrix, candidate),
    )
    return list(order), {
        "method": "exact Weighted-TSP adaptation",
        "objective": _path_cost(matrix, order),
        "uses_g2a": True,
        "uses_a2g": True,
        "uses_payloads": True,
        "formula": "flight + payload/A2G_rate + 0.5*G2A_outage_risk",
        "exact": True,
    }


def eega_final(level_or_payloads="low", *, seed=PROTOCOL.training_seed, **_):
    _, payloads = _payloads(level_or_payloads)
    order, meta = eega_order(
        payloads,
        nodes_km=final_nodes_km(),
        maps=FinalMapAdapterKm(),
        seed=int(seed),
        population=24,
        generations=200,
        speed_mps=PROTOCOL.speed_max_mps,
    )
    return [int(node) for node in order], meta


def sa_distance_final(level_or_payloads="low", *, seed=PROTOCOL.training_seed, **_):
    order, meta = distance_sa_order(
        nodes_km=final_nodes_km(),
        seed=int(seed),
        sweeps=4000,
    )
    return [int(node) for node in order], meta


def sa_g2a_final(level_or_payloads="low", *, seed=PROTOCOL.training_seed, **_):
    order, meta = sa_order(
        nodes_km=final_nodes_km(),
        maps=FinalMapAdapterKm(),
        seed=int(seed),
        sweeps=4000,
        outage_probability_threshold=PROTOCOL.outage_probability_threshold,
        speed_mps=PROTOCOL.speed_max_mps,
    )
    return [int(node) for node in order], meta


def service_sa_final(level_or_payloads="low", *, seed=PROTOCOL.training_seed, **_):
    _, payloads = _payloads(level_or_payloads)
    order, meta = service_sa_order(
        payloads,
        nodes_km=final_nodes_km(),
        maps=FinalMapAdapterKm(),
        seed=int(seed),
        sweeps=4000,
        speed_mps=PROTOCOL.speed_max_mps,
    )
    return [int(node) for node in order], meta


def yang_final(level_or_payloads="low", *, seed=PROTOCOL.training_seed, **_):
    _, payloads = _payloads(level_or_payloads)
    order, meta = yang_order(
        payloads,
        nodes_km=final_nodes_km(),
        maps=FinalMapAdapterKm(),
        speed_mps=PROTOCOL.speed_max_mps,
    )
    return [int(node) for node in order], meta


def mco_astar_eeap_pso_final(
    level_or_payloads="low",
    *,
    seed=PROTOCOL.training_seed,
    **_,
):
    _, payloads = _payloads(level_or_payloads)
    order, meta = eeap_pso_order(
        payloads,
        nodes_km=final_nodes_km(),
        maps=FinalMapAdapterKm(),
        seed=int(seed),
        particles=80,
        iterations=200,
    )
    meta = {
        **meta,
        "pipeline": "MCO-A* + EEAP-PSO",
        "order_layer": "EEAP-PSO",
        "trajectory_layer": "MCO-A*",
        "fixed_priga_order": False,
    }
    return [int(node) for node in order], meta


__all__ = [
    "communication_tsp_final",
    "distance_tsp_final",
    "eega_final",
    "final_nodes_km",
    "mco_astar_eeap_pso_final",
    "sa_distance_final",
    "sa_g2a_final",
    "service_sa_final",
    "solve_final_priga",
    "weighted_tsp_final",
    "yang_final",
]
