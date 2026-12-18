"""Canonical algorithm labels used in the final manuscript figures."""

from __future__ import annotations


METHOD_SOURCE_LABELS = {
    "drm_ho": "DRM-HO",
    "distance_tsp_ca_td3": "Distance-TSP + CA-TD3",
    "mco_astar_eeap_pso": "MCO-A* + EEAP-PSO",
    "capud_g2a_tsp_ppo": "CAPUD + PPO",
    "eega_td3": "EEGA + TD3",
    "sa_d3qn": "SA-D3QN",
}

METHOD_DISPLAY_LABELS = {
    "drm_ho": "DRM-HO",
    "distance_tsp_ca_td3": "Distance-TSP + CA-TD3",
    "mco_astar_eeap_pso": "Algorithm in [32]",
    "capud_g2a_tsp_ppo": "Algorithm in [34]",
    "eega_td3": "Algorithm in [33]",
    "sa_d3qn": "Algorithm in [35]",
}
