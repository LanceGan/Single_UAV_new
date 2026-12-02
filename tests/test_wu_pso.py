import math

import numpy as np
import pytest

from simulation_protocol import PROTOCOL
from wu_dual_radio import WuPath
from wu_pso import (
    WuEnergyParameters,
    WuPSOSettings,
    route_metrics,
    solve_order_with_wu_pso,
)


def _path(source, target, points):
    points = np.asarray(points, dtype=float)
    lengths = np.linalg.norm(np.diff(points, axis=0), axis=1)
    return WuPath(
        source_node=source,
        target_node=target,
        status="success",
        node_indices=(source, target),
        points_m=points,
        length_m=float(lengths.sum()),
        mean_rate_mb_s=10.0,
        max_cop=0.0,
        peak_continuous_outage_s=0.0,
        min_rsrp_dbm=-60.0,
        expansions=1,
        cop_samples=np.zeros(len(points), dtype=float),
        rsrp_samples_dbm=np.full(len(points), -60.0),
        rate_samples_mb_s=np.full(len(points), 10.0),
    )


class _Library:
    def __init__(self):
        self.nodes = np.array(
            [(0.0, 0.0), *[(float(i), 0.0) for i in range(1, 9)], (9.0, 0.0)]
        )

    def path(self, source, target):
        return _path(int(source), int(target), [self.nodes[source], self.nodes[target]])

    def route_paths(self, order):
        route = (0, *[int(node) + 1 for node in order], 9)
        return [self.path(a, b) for a, b in zip(route, route[1:])]


def test_energy_model_reproduces_wu_optimal_speed():
    parameters = WuEnergyParameters()
    speeds = np.linspace(1.0, 40.0, 100000)
    energy_per_m = np.asarray(
        [parameters.energy_j_per_m(float(speed)) for speed in speeds]
    )
    optimum = float(speeds[int(np.argmin(energy_per_m))])
    assert optimum == pytest.approx(29.09, abs=0.03)
    assert parameters.energy_j_per_m(20.0) == pytest.approx(22.1243, abs=1e-3)


def test_route_metrics_computes_flight_upload_and_energy():
    metrics = route_metrics(
        _Library(), list(range(8)), PROTOCOL.payloads("low")
    )
    route_nodes = metrics["route_nodes"]
    distance = sum(abs(b - a) for a, b in zip(route_nodes, route_nodes[1:]))
    assert metrics["flight_distance_m"] == pytest.approx(distance)
    assert metrics["flight_time_s"] == pytest.approx(distance / 20.0)
    assert metrics["upload_time_s"] == pytest.approx(
        PROTOCOL.payloads("low").sum() / 10.0
    )
    assert metrics["energy_j"] == pytest.approx(distance * WuEnergyParameters().energy_j_per_m(20.0))
    assert metrics["path_success"]


def test_wu_pso_is_reproducible_and_returns_legal_order():
    library = _Library()
    settings = WuPSOSettings(particles=12, iterations=8, seed=4)
    first, first_meta = solve_order_with_wu_pso(
        library, PROTOCOL.payloads("low"), objective="mission", settings=settings
    )
    second, second_meta = solve_order_with_wu_pso(
        library, PROTOCOL.payloads("low"), objective="mission", settings=settings
    )
    assert first == second
    assert sorted(first) == list(range(8))
    assert first_meta["best_fitness"] == second_meta["best_fitness"]
