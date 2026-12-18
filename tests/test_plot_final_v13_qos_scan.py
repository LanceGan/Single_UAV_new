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
        ("low", 4.0),
        ("medium", 2.0),
        ("medium", 4.0),
        ("high", 2.0),
        ("high", 4.0),
    }
    for row in rows:
        expected = row["cmax_s"] <= row["qos_s"] + 1e-9
        assert bool(row["qos_feasible"]) is expected


def test_qos_scan_annotation_labels_use_one_decimal():
    assert qos_plot._value_label(601.4000001) == "601.4"
    assert math.isclose(float(qos_plot._value_label(4.04)), 4.0)


def test_qos_scan_uses_symbol_free_axis_labels_and_power_profile_legend():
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
        "low": "Iˡᵒʷ",
        "medium": "Iᵐᵉᵈⁱᵘᵐ",
        "high": "Iʰⁱᵍʰ",
    }


def test_qos_scan_has_no_reference_dashed_lines_or_long_infeasible_label():
    source = Path(qos_plot.__file__).read_text(encoding="utf-8")
    assert "axvline(" not in source
    assert "figure.legend(" not in source
    assert "QoS limit y = Q" not in source
    assert 'label="QoS violation"' in source
    assert 'label="Infeasible"' not in source
    assert "Infeasible (peak > Q)" not in source
