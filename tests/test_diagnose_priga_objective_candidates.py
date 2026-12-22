import numpy as np
import pytest

import diagnose_priga_objective_candidates as diagnostic


@pytest.fixture(scope="module")
def problem():
    return diagnostic._build_problem()


def _winner(problem, payloads, variant):
    result = diagnostic._evaluate_candidate(problem, payloads, variant)
    order, cost, _ = diagnostic._winner_and_margin(problem, result)
    return tuple(order), cost, result


def test_current_objective_is_invariant_to_payload_scaling(problem):
    payload = diagnostic._payloads("low")
    first_order, first_cost, first = _winner(
        problem, payload, "current"
    )
    second_order, second_cost, second = _winner(
        problem, payload * 3.0, "current"
    )

    assert first_order == second_order
    assert second_cost == pytest.approx(first_cost, abs=1e-12)
    np.testing.assert_allclose(second.costs, first.costs, atol=1e-12)


def test_shared_time_and_upload_gap_restore_scale_sensitivity(problem):
    payload = diagnostic._payloads("medium")
    for variant in ("shared_time", "upload_gap"):
        _, base_cost, _ = _winner(problem, payload, variant)
        _, scaled_cost, _ = _winner(problem, payload * 3.0, variant)
        assert scaled_cost > base_cost


def test_upload_gap_is_zero_at_low_and_positive_at_high(problem):
    low_order, _, low = _winner(
        problem, diagnostic._payloads("low"), "upload_gap"
    )
    high_order, _, high = _winner(
        problem, diagnostic._payloads("high"), "upload_gap"
    )
    low_index = problem.order_index[low_order]
    high_index = problem.order_index[high_order]

    assert low.upload_gap_s[low_index] == pytest.approx(0.0, abs=1e-12)
    assert low.upload_gap_s.min() >= 0.0
    assert high.upload_gap_s[high_index] > 50.0


@pytest.mark.parametrize(
    "payload",
    (
        diagnostic.REPRESENTATIVE_MEDIUM_700_MB,
        diagnostic.REPRESENTATIVE_HIGH_1000_MB,
    ),
)
def test_representative_profile_switch_is_driven_by_upload_gap(
    problem,
    payload,
):
    current_order, _, _ = _winner(problem, payload, "current")
    shared_order, _, _ = _winner(problem, payload, "shared_time")
    gap_order, _, _ = _winner(problem, payload, "upload_gap")

    assert current_order == (1, 8, 6, 5, 3, 2, 7, 4)
    assert shared_order == current_order
    assert gap_order == (1, 8, 6, 5, 4, 7, 2, 3)


def test_user_example_spatial_example_is_not_treated_as_unique_target(
    problem,
):
    expected = (1, 8, 6, 5, 3, 2, 7, 4)
    for variant in diagnostic.VARIANTS:
        order, _, _ = _winner(
            problem,
            diagnostic.USER_EXAMPLE_MEDIUM_SWAP,
            variant,
        )
        assert order == expected


def test_official_orders_stay_unchanged_and_high_gap_narrows(problem):
    expected = (1, 8, 6, 5, 3, 2, 7, 4)
    for level in diagnostic.LEVELS:
        for variant in diagnostic.VARIANTS:
            order, _, _ = _winner(
                problem, diagnostic._payloads(level), variant
            )
            assert order == expected

    result = diagnostic._evaluate_candidate(
        problem,
        diagnostic._payloads("high"),
        "upload_gap",
    )
    ranked = diagnostic._ranked_indices(result.costs)
    gap = result.costs[ranked[1]] - result.costs[ranked[0]]
    assert gap == pytest.approx(0.005609232787643581, abs=1e-12)
