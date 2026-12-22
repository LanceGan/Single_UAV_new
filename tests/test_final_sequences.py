import itertools

import numpy as np
import pytest

import final_sequences as seq


@pytest.mark.parametrize(
    "solver",
    (
        seq.distance_tsp_final,
        seq.communication_tsp_final,
        seq.weighted_tsp_final,
        seq.sa_distance_final,
    ),
)
def test_final_sequence_solvers_return_legal_eight_point_permutations(solver):
    order, meta = solver("low", seed=1)
    assert sorted(order) == list(range(1, 9))
    assert meta


def test_final_priga_is_reproducible_and_has_no_exact_fallback():
    first, first_meta = seq.solve_final_priga(
        "low", seed=1, population=8, generations=15
    )
    second, second_meta = seq.solve_final_priga(
        "low", seed=1, population=8, generations=15
    )
    assert first == second
    assert first_meta["exact_fallback_used"] is False
    assert first_meta["population"] == 8
    assert first_meta["generations"] == 15
    assert (
        "full-route maximum probability-weighted contiguous"
        in first_meta["formula"]
    )
    assert (
        first_meta["contiguous_outage_mode"]
        == "probability_weighted_since_last_recovery"
    )
    assert first_meta["qos_enforced_by"].startswith("trajectory evaluation")
    assert first_meta["cumulative_outage_used_in_p1"] is False
    assert first_meta["route_contiguous_outage_proxy_s"] >= 0.0
    assert (
        first_meta["objective_variant"]
        == "upload_gap_unified_time_v1"
    )
    assert first_meta["segment_time_weight"] == pytest.approx(1.0)
    assert first_meta["upload_delay_weight"] == pytest.approx(1.0)
    assert first_meta["contiguous_outage_weight"] == pytest.approx(1.0)
    assert (
        first_meta["legacy_upload_reference_used_in_objective"]
        is False
    )


def test_each_load_level_produces_a_legal_priga_order():
    orders = {}
    for level in ("low", "medium", "high"):
        order, meta = seq.solve_final_priga(
            level, seed=1, population=8, generations=10
        )
        assert sorted(order) == list(range(1, 9))
        assert meta["exact_fallback_used"] is False
        orders[level] = order
    assert len(orders) == 3


def test_priga_uses_probability_weighted_outage_episodes():
    class PiecewiseMap:
        @staticmethod
        def a2g_nominal_rate_mb_s(_point):
            return 10.0

        @staticmethod
        def g2a_probability(point):
            local_x = float(point[0]) % 100.0
            if local_x < 30.0:
                return 0.8
            if local_x < 60.0:
                return 0.2
            return 0.6

    features = seq._sample_edge_features(
        PiecewiseMap(),
        np.asarray([[0.0, 0.0], [100.0, 0.0]], dtype=float),
        sample_spacing_m=2.0,
    )

    # 50 post-departure samples over 100 m give 0.1 s per sample.
    # Outage runs are weighted by their probability: .8 * 14 * .1 and
    # (.6 * 20 + .8) * .1.  Legacy binary fields remain available for baselines.
    assert features["outage_risk_s"][0, 1] == pytest.approx(3.5)
    assert features["outage_peak_s"][0, 1] == pytest.approx(2.1)
    assert features["outage_weighted_prefix_s"][0, 1] == pytest.approx(1.12)
    assert features["outage_weighted_suffix_s"][0, 1] == pytest.approx(1.28)
    assert features["outage_weighted_peak_s"][0, 1] == pytest.approx(1.28)


def test_priga_route_cmax_connects_outage_across_inspection_points():
    class AllOutageMap:
        @staticmethod
        def a2g_nominal_rate_mb_s(_point):
            return 10.0

        @staticmethod
        def g2a_probability(_point):
            return 0.8

    features = seq._sample_edge_features(
        AllOutageMap(),
        np.asarray(
            [[0.0, 0.0], [20.0, 0.0], [40.0, 0.0]],
            dtype=float,
        ),
        sample_spacing_m=2.0,
    )

    assert features["outage_peak_s"][0, 1] == pytest.approx(1.0)
    assert features["outage_weighted_peak_s"][0, 1] == pytest.approx(0.8)
    assert seq._route_contiguous_outage_s((1,), features) == pytest.approx(1.6)


def test_priga_cost_uses_continuous_peak_not_cumulative_exposure(monkeypatch):
    class PiecewiseMap:
        @staticmethod
        def a2g_nominal_rate_mb_s(_point):
            return 10.0

        @staticmethod
        def g2a_probability(point):
            local_x = float(point[0]) % 100.0
            if local_x < 30.0:
                return 0.8
            if local_x < 60.0:
                return 0.2
            return 0.6

    nodes_m = np.column_stack(
        (np.arange(10, dtype=float) * 100.0, np.zeros(10, dtype=float))
    )
    payloads = np.zeros(8, dtype=float)
    payloads[0] = 10.0
    monkeypatch.setattr(
        seq,
        "_payloads",
        lambda _level: ("test", payloads.copy()),
    )
    monkeypatch.setattr(seq, "final_nodes_km", lambda: nodes_m / 1000.0)
    monkeypatch.setattr(seq, "FinalRadioMaps", lambda _directory: PiecewiseMap())
    seq._weighted_matrices.cache_clear()
    try:
        _, features, cost, _, _ = seq._weighted_matrices("test")
    finally:
        seq._weighted_matrices.cache_clear()

    # The 100 m edge takes 5 s at 20 m/s and the 10 MB upload takes 1 s.
    # Scheme 2 uses (max(5, 1) + 1) / 45 s = 6 / 45.
    assert cost[1, 2] == pytest.approx(6.0 / 45.0)
    assert cost[1, 2] != pytest.approx(
        5.0 + 1.0 + features["outage_risk_s"][1, 2]
    )


def test_priga_scheme2_counts_upload_gap_when_upload_exceeds_flight(
    monkeypatch,
):
    class SlowA2GMap:
        @staticmethod
        def a2g_nominal_rate_mb_s(_point):
            return 1.0

        @staticmethod
        def g2a_probability(_point):
            return 0.0

    nodes_m = np.column_stack(
        (
            np.zeros(10, dtype=float),
            np.asarray(
                [0, 20, 60, 80, 100, 120, 140, 160, 180, 200],
                dtype=float,
            ),
        )
    )
    payloads = np.asarray([20.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    monkeypatch.setattr(seq, "final_nodes_km", lambda: nodes_m / 1000.0)
    monkeypatch.setattr(seq, "FinalRadioMaps", lambda _directory: SlowA2GMap())
    monkeypatch.setattr(
        seq,
        "_priga_reference_scales",
        lambda _payloads: (4.0, 100.0, 5.0),
    )
    _, features, cost, _, _ = seq._weighted_matrices_from_payloads(
        payloads
    )

    # 1 -> 2 is 40 m: T=2 s while upload delay is 20 s.
    # max(2,20) + 20 = 40; normalized by a 4 s reference.
    assert features["priga_upload_gap_s"][1, 2] == pytest.approx(18.0)
    assert cost[1, 2] == pytest.approx(10.0)


def test_priga_accepts_an_explicit_custom_payload_vector():
    order, meta = seq.solve_final_priga(
        (120.0, 125.0, 130.0, 130.0, 90.0, 90.0, 100.0, 115.0),
        population=4,
        generations=1,
    )

    assert sorted(order) == list(range(1, 9))
    assert meta["method"] == "PRIGA (pure GA, best-so-far)"


def test_priga_rate_average_uses_only_post_departure_samples():
    class DepartureRateMap:
        @staticmethod
        def a2g_nominal_rate_mb_s(point):
            return 100.0 if float(point[0]) == 0.0 else 10.0

        @staticmethod
        def g2a_probability(_point):
            return 0.0

    features = seq._sample_edge_features(
        DepartureRateMap(),
        np.asarray([[0.0, 0.0], [10.0, 0.0]], dtype=float),
        sample_spacing_m=2.0,
    )

    assert features["mean_rate_mb_s"][0, 1] == pytest.approx(10.0)


def test_priga_order_is_the_unique_global_optimum_over_all_permutations():
    expected = {
        "low": 2.031474729277505,
        "medium": 2.4809248913406665,
        "high": 3.005063655454543,
    }
    expected_gaps = {
        "low": 0.06838701978759376,
        "medium": 0.07921611226272862,
        "high": 0.005609232787643581,
    }
    optimum = (1, 8, 6, 5, 3, 2, 7, 4)

    for level, expected_cost in expected.items():
        _, features, base, _, _ = seq._weighted_matrices(level)
        costs = [
            (
                seq._path_cost(base, order)
                + seq._route_contiguous_outage_s(order, features)
                / features["priga_outage_reference_s"],
                order,
            )
            for order in itertools.permutations(range(1, 9))
        ]
        costs.sort(key=lambda item: item[0])

        assert costs[0][1] == optimum
        assert costs[0][0] == pytest.approx(expected_cost, abs=1e-12)
        assert costs[1][0] - costs[0][0] == pytest.approx(
            expected_gaps[level],
            abs=1e-12,
        )
        assert sum(abs(cost - costs[0][0]) <= 1e-12 for cost, _ in costs) == 1
