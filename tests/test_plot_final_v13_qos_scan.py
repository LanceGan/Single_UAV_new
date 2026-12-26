import math
from pathlib import Path

import plot_final_v13_qos_scan as qos_plot


def test_qos_scan_includes_peak_outage_figure():
    assert qos_plot.METRICS == (
        "task_time",
        "transmission_delay",
        "outage_peak",
    )
    assert qos_plot._metric_spec("outage_peak")["field"] == "cmax_s"


def test_qos_scan_infeasible_points_follow_constraint():
    rows = qos_plot._ordered_rows()
    assert len(rows) == 18
    infeasible = {
        (row["level"], row["qos_s"])
        for row in rows
        if qos_plot._infeasible(row)
    }
    assert infeasible == {
        ("low", 2.0),
        ("medium", 2.0),
        ("high", 2.0),
        ("high", 4.0),
    }
    for row in rows:
        expected = row["cmax_s"] <= row["qos_s"] + 1e-9
        assert bool(row["qos_feasible"]) is expected


def test_qos_scan_uses_v15_scan_and_current_mixed_e2e_q5():
    scan = qos_plot._load_scan_rows()
    q5 = qos_plot._load_q5_rows()
    assert qos_plot.SCAN_ROOT.name == (
        "e5-official-v15-drm-qos-scan-1000ep-v1"
    )
    assert qos_plot.REFERENCE_ROOT.name == (
        "e5-official-v15-e2e-v14-baseline-orders-v1"
    )
    assert {
        row["source_kind"] for row in scan.values()
    } == {"1000ep_qos_scan_v15_lookahead_on"}
    assert {
        row["lookahead_mode"] for row in scan.values()
    } == {"Lookahead-On"}
    assert {
        row["source_kind"] for row in q5.values()
    } == {"current_v15_mixed_e2e"}
    assert {
        level: row["lookahead_mode"]
        for (_, level), row in q5.items()
    } == {
        "low": "Lookahead-On",
        "medium": "Lookahead-On",
        "high": "Lookahead-Off",
    }
    assert math.isclose(q5[(5.0, "low")]["task_time_s"], 542.3)
    assert math.isclose(q5[(5.0, "medium")]["task_time_s"], 653.6)
    assert math.isclose(q5[(5.0, "high")]["task_time_s"], 624.4)


def test_qos_scan_annotation_labels_use_one_decimal():
    assert qos_plot._value_label(601.4000001) == "601.4"
    assert math.isclose(float(qos_plot._value_label(4.04)), 4.0)


def test_qos_scan_uses_symbol_free_axis_labels_and_reference_legend():
    assert qos_plot._metric_spec("task_time")["ylabel"] == (
        "Mission Completion Time (s)"
    )
    assert qos_plot._metric_spec("transmission_delay")["ylabel"] == (
        "Transmission Delay (s)"
    )
    assert qos_plot._metric_spec("outage_peak")["ylabel"] == (
        "Peak continuous G2A outage time (s)"
    )
    assert qos_plot.LEVEL_LABELS == {
        "low": r"$\mathbf{I}^{\mathrm{low}}$",
        "medium": r"$\mathbf{I}^{\mathrm{medium}}$",
        "high": r"$\mathbf{I}^{\mathrm{high}}$",
    }
    assert qos_plot._metric_spec("task_time")["ylim"] == (480.0, 740.0)
    assert qos_plot._metric_spec("transmission_delay")["ylim"] == (
        80.0,
        420.0,
    )
    assert qos_plot._metric_spec("outage_peak")["ylim"] == (0.0, 10.5)


def test_qos_scan_matches_reference_style_and_preserves_palette():
    assert qos_plot.LEVEL_COLORS == {
        "low": "#202020",
        "medium": "#C2185B",
        "high": "#1565C0",
    }
    assert qos_plot.INFEASIBLE_COLOR == "#111111"
    assert (
        qos_plot.STYLE_WIDTH_IN,
        qos_plot.STYLE_HEIGHT_IN,
    ) == (7.6, 5.6)
    assert qos_plot.STYLE_LINE_WIDTH == 1.85
    assert qos_plot.STYLE_MARKER_SIZE == 6.4
    assert qos_plot.STYLE_VALUE_FONT_SIZE == 11.0


def test_qos_scan_has_no_vertical_reference_or_external_legend():
    source = Path(qos_plot.__file__).read_text(encoding="utf-8")
    assert "axvline(" not in source
    assert "figure.legend(" not in source
    assert "QoS limit y = Q" not in source
    assert 'label="QoS violation"' in source
    assert 'label="Infeasible"' not in source
    assert "Infeasible (peak > Q)" not in source
    assert 'loc=spec["legend_loc"]' in source
    assert "bbox_to_anchor=spec[\"legend_anchor\"]" in source
    assert 'linestyle="--"' in source
