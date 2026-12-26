import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import plot_jl_sensitivity_v15_all_levels_bars as bars


def test_bar_panels_use_zero_baselines():
    for metric in ("objective", "outage", "rate"):
        assert bars.BAR_METRICS[metric]["ylim"][0] == 0.0


def test_grouped_bar_counts_and_infeasible_omission():
    rows = bars.load_rows()
    figure, axis = plt.subplots()
    bars._draw_panel(axis, rows, sweep="J", metric="objective")
    assert len(axis.patches) == 15
    plt.close(figure)

    figure, axis = plt.subplots()
    bars._draw_panel(axis, rows, sweep="L", metric="objective")
    # 30 bars minus the one infeasible High point at L=4.
    assert len(axis.patches) == 29
    plt.close(figure)


def test_legend_contains_only_level_and_status_entries():
    handles = bars._legend_handles(include_infeasible=True)
    labels = [handle.get_label() for handle in handles]
    assert labels == [
        r"$I^{\mathrm{low}}$",
        r"$I^{\mathrm{medium}}$",
        r"$I^{\mathrm{high}}$",
        "QoS violation",
        "Infeasible",
    ]
    assert "E2E High reference" not in labels
    assert "Sensitivity runs (100 episodes)" not in labels
