from pathlib import Path

import compute_inspection_order_metrics as metrics


def test_final_inspection_method_set_matches_e2():
    assert [item[1] for item in metrics.METHODS] == [
        "PRIGA",
        "Yang-style",
        "EEGA",
        "DRL-SA (G2A-aware SA)",
        "SA-D3QN (distance-only SA)",
        "EEAP-PSO",
    ]


def test_order_cache_matches_frozen_protocol():
    cache = metrics._cached_orders()
    assert set(("drm_ho", "eega_td3", "sa_d3qn", "mco_astar_eeap_pso")) <= set(
        cache
    )


def test_route_nodes_include_start_and_end():
    order = list(range(1, 9))
    route = metrics._route_nodes(order)
    assert route.shape == (10, 2)
    assert route[0].tolist() == [262.0, 265.0]
    assert route[-1].tolist() == [1895.0, 1112.0]
