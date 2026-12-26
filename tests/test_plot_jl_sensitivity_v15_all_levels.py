import pytest

import plot_jl_sensitivity_v15_all_levels as plot


def test_all_levels_load_14_points_each():
    rows = plot.load_rows()
    assert len(rows) == 42
    for level in plot.LEVELS:
        assert sum(row["level"] == level for row in rows) == 14


@pytest.mark.parametrize(
    ("level", "profile_id", "corrected"),
    [
        ("low", "J16_L5", 685.2),
        ("low", "J8_L9", 671.6),
        ("medium", "J8_L7", 925.3),
    ],
)
def test_corrected_objectives_are_used_in_combined_source(
    level,
    profile_id,
    corrected,
):
    rows = plot.load_rows()
    row = next(
        item
        for item in rows
        if item["level"] == level
        and item["profile_id"] == profile_id
    )
    assert row["objective_overridden"] is True
    assert row["objective_s"] == pytest.approx(corrected)


def test_default_coordinate_is_part_of_every_connected_curve():
    rows = plot.load_rows()
    for level in plot.LEVELS:
        j_segments = plot._segments(rows, "J", "objective", level)
        assert len(j_segments) == 1
        assert [point[0] for point in j_segments[0]] == [
            4.0,
            6.0,
            8.0,
            12.0,
            16.0,
        ]
        l_segments = plot._segments(rows, "L", "objective", level)
        if level == "high":
            assert [
                [point[0] for point in segment]
                for segment in l_segments
            ] == [
                [1.0, 2.0, 3.0],
                [5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
            ]
        else:
            assert len(l_segments) == 1
            assert [point[0] for point in l_segments[0]] == [
                float(value) for value in range(1, 11)
            ]


def test_status_legend_entries_follow_the_panel_data():
    rows = plot.load_rows()
    j_handles = plot._legend_handles(
        include_infeasible=plot._include_infeasible(
            rows, "J", "objective"
        )
    )
    l_handles = plot._legend_handles(
        include_infeasible=plot._include_infeasible(
            rows, "L", "objective"
        )
    )
    j_labels = [handle.get_label() for handle in j_handles]
    l_labels = [handle.get_label() for handle in l_handles]
    assert j_labels == [
        r"$I^{\mathrm{low}}$",
        r"$I^{\mathrm{medium}}$",
        r"$I^{\mathrm{high}}$",
        "QoS violation",
    ]
    assert l_labels[-1] == "Infeasible"
    assert "E2E High reference" not in j_labels + l_labels
    assert "Sensitivity runs (100 episodes)" not in j_labels + l_labels
