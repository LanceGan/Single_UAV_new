import numpy as np

import plot_e1_lookahead_performance_bars as bars


def test_formal_e1_point_matrix_has_three_levels_and_two_modes():
    points = bars.load_points(bars.SOURCE_CSV)
    assert len(points) == 6
    assert {
        (point["level"], point["mode"])
        for point in points
    } == {
        (level, mode)
        for level in bars.LEVELS
        for mode in bars.MODES
    }


def test_formal_e1_expected_values_and_objective_consistency():
    points = {
        (point["level"], point["mode"]): point
        for point in bars.load_points(bars.SOURCE_CSV)
    }
    assert points[("medium", "on")]["optimization_objective_s"] == 911.4
    assert points[("high", "off")]["optimization_objective_s"] == 994.3
    for point in points.values():
        assert np.isclose(
            point["optimization_objective_s"],
            point["task_time_s"] + point["transmission_delay_s"],
        )


def test_three_metric_axes_and_titles():
    assert [(spec.key, spec.ylabel) for spec in bars.METRICS] == [
        ("objective", "Optimization objective value (s)"),
        ("outage", "Peak continuous G2A outage time (s)"),
        ("rate", "Average uplink rate (MB/s)"),
    ]


def test_all_points_fit_declared_axis_ranges():
    points = bars.load_points(bars.SOURCE_CSV)
    for spec in bars.METRICS:
        lower, upper = spec.ylim
        for point in points:
            value = point[spec.field]
            assert lower <= value <= upper


def test_mode_colors_and_labels_are_fixed():
    assert bars.LABELS == {
        "on": "Lookahead-On",
        "off": "Lookahead-Off",
    }
    assert bars.COLORS == {
        "on": "#0072B2",
        "off": "#D55E00",
    }
