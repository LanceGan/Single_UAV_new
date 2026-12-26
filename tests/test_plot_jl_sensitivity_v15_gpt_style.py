import plot_jl_sensitivity_v15_gpt_style as style


def test_reference_palette_and_markers():
    assert style.COLORS == {
        "low": "#4C78A8",
        "medium": "#E47C15",
        "high": "#4D9945",
    }
    assert style.MARKERS == {
        "low": "o",
        "medium": "s",
        "high": "^",
    }
    assert style.VIOLATION_COLOR == "#C92C30"
    assert style.INFEASIBLE_COLOR == "#777777"
    assert style.LEGEND_LABELS == {
        "low": r"$\mathbf{I}^{\mathrm{low}}$",
        "medium": r"$\mathbf{I}^{\mathrm{medium}}$",
        "high": r"$\mathbf{I}^{\mathrm{high}}$",
    }


def test_high_l_curve_breaks_at_infeasible_l4():
    rows = style.load_rows()
    segments = style._segments(rows, "L", "high")
    assert [
        [row["L"] for row in segment]
        for segment in segments
    ] == [
        [1, 2, 3],
        [5, 6, 7, 8, 9, 10],
    ]
    assert 4 not in style.LABEL_POSITIONS["L"]["high"]


def test_every_complete_point_has_a_reference_label_position():
    rows = style.load_rows()
    for sweep in ("J", "L"):
        for level in style.LEVELS:
            for row in style._sweep_rows(rows, sweep, level):
                key = int(row["J" if sweep == "J" else "L"])
                if row["mission_complete"]:
                    assert key in style.LABEL_POSITIONS[sweep][level]
                else:
                    assert key not in style.LABEL_POSITIONS[sweep][level]


def test_corrected_objectives_are_present():
    rows = style.load_rows()
    by_key = {
        (row["level"], row["profile_id"]): row
        for row in rows
    }
    assert by_key[("low", "J16_L5")]["raw_objective_s"] == 635.2
    assert by_key[("low", "J16_L5")]["objective_s"] == 685.2
    assert by_key[("low", "J16_L5")]["objective_overridden"] is True
    assert by_key[("low", "J8_L9")]["objective_s"] == 671.6
    assert by_key[("medium", "J8_L7")]["objective_s"] == 925.3
