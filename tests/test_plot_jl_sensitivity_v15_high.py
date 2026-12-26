from pathlib import Path

import pytest

import plot_jl_sensitivity_v15_high as plot


def test_rows_include_reference_and_incomplete_point():
    rows = plot.load_rows()
    assert len(rows) == 14
    by_id = {row["profile_id"]: row for row in rows}
    reference = by_id["J8_L5"]
    assert reference["is_reference"] is True
    assert reference["source_kind"] == "current_v15_e2e_reference"
    assert reference["lookahead_mode"] == "Lookahead-Off"
    assert reference["line_valid"] is False
    assert reference["objective_s"] == (
        reference["task_time_s"] + reference["transmission_delay_s"]
    )
    incomplete = by_id["J8_L4"]
    assert incomplete["mission_complete"] is False
    assert incomplete["objective_s"] is None
    assert incomplete["line_valid"] is False


def test_j_sweep_connects_only_non_reference_runs():
    rows = plot.load_rows()
    segments = plot._segments(rows, "J", "objective")
    assert len(segments) == 1
    assert [point[0] for point in segments[0]] == [4.0, 6.0, 12.0, 16.0]


def test_l_sweep_breaks_at_incomplete_l4():
    rows = plot.load_rows()
    segments = plot._segments(rows, "L", "objective")
    assert [
        [point[0] for point in segment]
        for segment in segments
    ] == [
        [1.0, 2.0, 3.0],
        [6.0, 7.0, 8.0, 9.0, 10.0],
    ]


def test_metric_labels_and_sources():
    assert plot.METRICS["objective"]["label"] == (
        "Mission completion + delay (s)"
    )
    assert plot.METRICS["outage"]["label"] == (
        "Peak continuous G2A outage time (s)"
    )
    assert plot.METRICS["rate"]["label"] == (
        "Average uplink rate (MB/s)"
    )
    source = Path(plot.__file__).read_text(encoding="utf-8")
    assert "set_title(" not in source
    assert "suptitle(" not in source
    assert "axis.grid(True" not in source


@pytest.mark.parametrize(
    ("level", "profile_id", "raw_objective", "corrected_objective"),
    [
        ("low", "J8_L9", 621.6, 671.6),
        ("medium", "J8_L7", 852.3, 925.3),
    ],
)
def test_declared_objective_overrides_are_applied(
    level,
    profile_id,
    raw_objective,
    corrected_objective,
):
    try:
        plot._configure_level(level)
        rows = plot.load_rows()
        row = next(
            item
            for item in rows
            if item["profile_id"] == profile_id
        )
        assert row["raw_objective_s"] == pytest.approx(raw_objective)
        assert row["objective_s"] == pytest.approx(corrected_objective)
        assert row["objective_overridden"] is True
        assert row["task_time_s"] + row["transmission_delay_s"] == (
            pytest.approx(raw_objective)
        )
        assert plot.REFERENCE_LABEL == f"E2E {level.capitalize()} reference"
    finally:
        plot._configure_level("high")


def test_high_has_no_objective_override_and_keeps_original_limits():
    plot._configure_level("high")
    rows = plot.load_rows()
    assert not any(row["objective_overridden"] for row in rows)
    assert plot.METRICS["objective"]["ylim"] == (970.0, 1250.0)
