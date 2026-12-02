"""PSO task-order layer for the Wu et al. baseline."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from typing import Sequence

import numpy as np

from simulation_protocol import PROTOCOL
from wu_dual_radio import WuPathLibrary


@dataclass(frozen=True)
class WuPSOSettings:
    particles: int = 100
    iterations: int = 100
    inertia: float = 0.1
    cognitive: float = 0.3
    social: float = 0.3
    seed: int = PROTOCOL.training_seed
    infeasible_penalty: float = 1e6


@dataclass(frozen=True)
class WuEnergyParameters:
    weight_n: float = 80.0
    profile_power_w: float = 79.8563
    tip_speed_mps: float = 120.0
    body_drag_ratio: float = 0.6
    air_density_kg_m3: float = 1.225
    rotor_solidity: float = 0.05
    rotor_area_m2: float = 0.503
    induced_power_correction: float = 0.1

    def induced_power_w(self) -> float:
        return (
            (1.0 + float(self.induced_power_correction))
            * float(self.weight_n) ** 1.5
            / math.sqrt(2.0 * float(self.air_density_kg_m3) * float(self.rotor_area_m2))
        )

    def induced_reference_speed_mps(self) -> float:
        return math.sqrt(
            float(self.weight_n)
            / (2.0 * float(self.air_density_kg_m3) * float(self.rotor_area_m2))
        )

    def propulsion_power_w(self, speed_mps: float) -> float:
        speed = float(speed_mps)
        if speed <= 0.0:
            raise ValueError("speed must be positive")
        v0 = self.induced_reference_speed_mps()
        induced = self.induced_power_w() * math.sqrt(
            max(
                0.0,
                math.sqrt(1.0 + speed**4 / (4.0 * v0**4))
                - speed**2 / (2.0 * v0**2),
            )
        )
        return (
            self.profile_power_w
            * (1.0 + 3.0 * speed**2 / self.tip_speed_mps**2)
            + 0.5
            * self.body_drag_ratio
            * self.air_density_kg_m3
            * self.rotor_solidity
            * self.rotor_area_m2
            * speed**3
            + induced
        )

    def energy_j_per_m(self, speed_mps: float) -> float:
        return self.propulsion_power_w(speed_mps) / float(speed_mps)


def route_metrics(
    library: WuPathLibrary,
    order: Sequence[int],
    payloads_mb: Sequence[float],
    *,
    speed_mps: float = PROTOCOL.speed_max_mps,
    energy_parameters: WuEnergyParameters = WuEnergyParameters(),
    include_upload: bool = True,
    rate_source: str = "a2g",
) -> dict[str, object]:
    """Evaluate one decoded order using Wu's pairwise path library."""
    order = [int(node) for node in order]
    if sorted(order) != list(range(8)):
        raise ValueError("order must be a permutation of 0..7")
    payloads = np.asarray(payloads_mb, dtype=float)
    if len(payloads) != 8:
        raise ValueError("P3 payload vector must contain eight entries")
    route_nodes = (0, *[node + 1 for node in order], 9)
    paths = library.route_paths(order)
    successful = all(path.success for path in paths)
    if successful:
        sail_distance = float(sum(path.length_m for path in paths))
        cop = np.concatenate([path.cop_samples for path in paths])
        current = peak = 0.0
        for probability in cop:
            if probability >= PROTOCOL.outage_probability_threshold:
                current += float(probability) * PROTOCOL.delta_t_s
                peak = max(peak, current)
            else:
                current = 0.0
        upload_s = 0.0
        if include_upload:
            for source, path in zip(route_nodes, paths):
                if 1 <= source <= 8:
                    if rate_source == "a2g":
                        planning_rate = path.mean_rate_mb_s
                    elif rate_source == "g2a_rsrp":
                        rsrp = np.asarray(path.rsrp_samples_dbm, dtype=float)
                        if len(rsrp) == 0:
                            planning_rate = 0.0
                        else:
                            sinr_linear = 10.0 ** (
                                (rsrp - PROTOCOL.g2a_noise_dbm) / 10.0
                            )
                            bps = (
                                PROTOCOL.bandwidth_mhz
                                * 1e6
                                * np.log2(1.0 + sinr_linear)
                            )
                            planning_rate = max(
                                float(np.mean(bps)) / 8e6,
                                1e-12,
                            )
                    elif rate_source == "none":
                        planning_rate = 1e-12
                    else:
                        raise ValueError(
                            "rate_source must be 'a2g', 'g2a_rsrp', or 'none'"
                        )
                    upload_s += float(payloads[source - 1]) / planning_rate
        flight_s = sail_distance / float(speed_mps)
        energy_j = sail_distance * energy_parameters.energy_j_per_m(speed_mps)
        qos_feasible = peak <= PROTOCOL.outage_budget_s
        max_cop = float(np.max(cop))
        min_rsrp = float(
            min(
                np.min(path.rsrp_samples_dbm)
                for path in paths
                if len(path.rsrp_samples_dbm)
            )
        )
    else:
        sail_distance = math.inf
        upload_s = math.inf
        flight_s = math.inf
        energy_j = math.inf
        peak = math.inf
        max_cop = math.inf
        min_rsrp = -math.inf
        qos_feasible = False
    return {
        "order": order,
        "route_nodes": list(route_nodes),
        "path_success": successful,
        "flight_distance_m": sail_distance,
        "flight_time_s": flight_s,
        "upload_time_s": upload_s,
        "mission_time_s": flight_s + upload_s if successful else math.inf,
        "energy_j": energy_j,
        "uses_a2g": bool(include_upload and rate_source == "a2g"),
        "rate_source": rate_source,
        "max_cop": max_cop,
        "min_rsrp_dbm": min_rsrp,
        "peak_continuous_outage_s": peak,
        "qos_feasible": qos_feasible,
        "path_statuses": [path.status for path in paths],
    }


def _fitness(
    order: Sequence[int],
    library: WuPathLibrary,
    payloads: np.ndarray,
    objective: str,
    settings: WuPSOSettings,
    planning_rate_source: str,
) -> tuple[float, dict[str, object]]:
    metrics = route_metrics(
        library,
        order,
        payloads,
        include_upload=(objective == "mission"),
        rate_source=(planning_rate_source if objective == "mission" else "none"),
    )
    if not metrics["path_success"]:
        return settings.infeasible_penalty, metrics
    qos_penalty = (
        0.0
        if metrics["qos_feasible"]
        else settings.infeasible_penalty + metrics["peak_continuous_outage_s"]
    )
    if objective == "energy":
        value = metrics["energy_j"] + qos_penalty
    elif objective == "mission":
        value = metrics["mission_time_s"] + qos_penalty
    else:
        raise ValueError("objective must be 'energy' or 'mission'")
    return float(value), metrics


def solve_order_with_wu_pso(
    library: WuPathLibrary,
    payloads_mb: Sequence[float],
    *,
    objective: str = "mission",
    planning_rate_source: str = "g2a_rsrp",
    settings: WuPSOSettings = WuPSOSettings(),
    n_inspections: int = 8,
) -> tuple[list[int], dict[str, object]]:
    """Random-key PSO; the paper omits its discrete decoding, documented here."""
    if n_inspections != 8:
        raise ValueError("the final P3 protocol has eight inspection nodes")
    rng = np.random.default_rng(int(settings.seed))
    payloads = np.asarray(payloads_mb, dtype=float)
    positions = rng.uniform(-1.0, 1.0, size=(settings.particles, n_inspections))
    velocities = rng.normal(0.0, 0.1, size=positions.shape)

    def decode(position: np.ndarray) -> list[int]:
        return [int(index) for index in np.argsort(position, kind="stable")]

    personal_best = positions.copy()
    evaluated = [
        _fitness(
            decode(position),
            library,
            payloads,
            objective,
            settings,
            planning_rate_source,
        )
        for position in positions
    ]
    personal_value = np.asarray([value for value, _ in evaluated], dtype=float)
    best_index = int(np.argmin(personal_value))
    global_best = personal_best[best_index].copy()
    global_value = float(personal_value[best_index])
    global_metrics = evaluated[best_index][1]
    history = [
        {
            "iteration": 0,
            "best_fitness": global_value,
            "best_order": decode(global_best),
        }
    ]

    for iteration in range(1, int(settings.iterations) + 1):
        r1 = rng.random(positions.shape)
        r2 = rng.random(positions.shape)
        velocities = (
            settings.inertia * velocities
            + settings.cognitive * r1 * (personal_best - positions)
            + settings.social * r2 * (global_best[None, :] - positions)
        )
        velocities = np.clip(velocities, -0.5, 0.5)
        positions = np.clip(positions + velocities, -1.0, 1.0)

        for index, position in enumerate(positions):
            value, metrics = _fitness(
                decode(position),
                library,
                payloads,
                objective,
                settings,
                planning_rate_source,
            )
            if value < personal_value[index] - 1e-12:
                personal_value[index] = value
                personal_best[index] = position.copy()
                if value < global_value - 1e-12:
                    global_value = float(value)
                    global_best = position.copy()
                    global_metrics = metrics
        if iteration == 1 or iteration % 10 == 0 or iteration == settings.iterations:
            history.append(
                {
                    "iteration": iteration,
                    "best_fitness": global_value,
                    "best_order": decode(global_best),
                }
            )

    order = decode(global_best)
    return order, {
        "method": "Wu A*-PSO task order",
        "objective": objective,
        "settings": asdict(settings),
        "random_key_encoding": "argsort(position), documented independent adaptation",
        "best_fitness": global_value,
        "best_metrics": global_metrics,
        "history": history,
        "uses_g2a": True,
        "planning_rate_source": planning_rate_source,
        "uses_a2g": objective == "mission" and planning_rate_source == "a2g",
        "uses_payloads": True,
    }


__all__ = [
    "WuEnergyParameters",
    "WuPSOSettings",
    "route_metrics",
    "solve_order_with_wu_pso",
]
