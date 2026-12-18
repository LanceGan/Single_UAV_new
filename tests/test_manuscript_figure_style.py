from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt

import manuscript_labels
import plot_e3_a2g_ablation_current as ablation_plot
import plot_final_v13_qos_scan as qos_plot
import plot_final_v13_timeseries as time_plot
import plot_final_v13_trajectories as trajectory_plot


ROOT = Path(__file__).resolve().parents[1]


def test_canonical_algorithm_labels():
    assert manuscript_labels.METHOD_DISPLAY_LABELS == {
        "drm_ho": "DRM-HO",
        "distance_tsp_ca_td3": "Distance-TSP + CA-TD3",
        "mco_astar_eeap_pso": "Algorithm in [32]",
        "capud_g2a_tsp_ppo": "Algorithm in [34]",
        "eega_td3": "Algorithm in [33]",
        "sa_d3qn": "Algorithm in [35]",
    }
    assert trajectory_plot.METHOD_DISPLAY == (
        manuscript_labels.METHOD_DISPLAY_LABELS
    )
    assert time_plot.METHOD_LABELS == (
        manuscript_labels.METHOD_DISPLAY_LABELS
    )
    assert manuscript_labels.METHOD_SOURCE_LABELS[
        "mco_astar_eeap_pso"
    ] == "MCO-A* + EEAP-PSO"


def test_rate_vs_delay_and_outage_phase_hide_distance_method():
    assert "distance_tsp_ca_td3" in time_plot.METHODS
    assert "distance_tsp_ca_td3" not in time_plot._plot_methods(
        "rate_vs_delay"
    )
    assert "distance_tsp_ca_td3" not in time_plot._plot_methods(
        "outage_phase"
    )
    assert "distance_tsp_ca_td3" in time_plot._plot_methods(
        "cumulative_upload"
    )


def test_final_plot_sources_do_not_set_axis_titles():
    for module in (
        trajectory_plot,
        time_plot,
        qos_plot,
        ablation_plot,
    ):
        source = Path(module.__file__).read_text(encoding="utf-8")
        assert "set_title(" not in source
        assert "suptitle(" not in source


def test_trajectory_axis_has_no_title():
    figure, axis = plt.subplots()
    trajectory_plot._style_axis(axis)
    assert axis.get_title() == ""
    plt.close(figure)
