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
