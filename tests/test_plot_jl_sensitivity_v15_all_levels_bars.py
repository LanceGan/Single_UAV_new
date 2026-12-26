import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import plot_jl_sensitivity_v15_all_levels_bars as bars


def test_bar_panels_use_rounded_lower_bounds_and_fine_ticks():
    expected_lowers = {
        ("J", "objective"): 600.0,
        ("L", "objective"): 600.0,
        ("J", "outage"): 2.0,
        ("L", "outage"): 2.0,
        ("J", "rate"): 2.5,
        ("L", "rate"): 2.6,
    }
    for key, lower in expected_lowers.items():
        assert bars.BAR_METRICS[key]["ylim"][0] == lower
        assert bars.BAR_METRICS[key]["minor_step"] > 0.0
    assert (
        bars.BAR_METRICS[("J", "objective")]["label"]
        == "Optimization objective value"
    )


def test_grouped_bar_counts_and_infeasible_omission():
    rows = bars.load_rows()
    figure, axis = plt.subplots()
    bars._draw_panel(axis, rows, sweep="J", metric="objective")
    assert len(axis.patches) == 15
    # Only QoS-feasible, completed points receive numeric labels.
    assert len(axis.texts) == 10
    plt.close(figure)

    figure, axis = plt.subplots()
    bars._draw_panel(axis, rows, sweep="L", metric="objective")
    # 30 bars minus the one infeasible High point at L=4.
    assert len(axis.patches) == 29
    assert len(axis.texts) == 18
    infeasible_x = 3.0 + bars.BAR_OFFSETS["high"]
    violation_x = [
        float(line.get_xdata()[0])
        for line in axis.lines
        if line.get_color().lower() == bars.VIOLATION_COLOR.lower()
        and len(line.get_xdata()) == 1
    ]
    assert all(
        not abs(x_value - infeasible_x) < 1e-9
        for x_value in violation_x
    )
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
