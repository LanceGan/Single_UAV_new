import plot_e1_fixed_priga_trajectories as plots


def test_e1_plot_has_four_methods_and_levels():
    records = plots._load_records()
    assert len(records) == 12
    assert {
        (record["method"], record["level"]) for record in records
    } == {
        (method, level)
        for _, method, _ in plots.METHODS
        for level in plots.LEVELS
    }


def test_only_high_capud_and_sa_are_incomplete():
    incomplete = {
        (record["method"], record["level"])
        for record in plots._load_records()
        if not record["complete"]
    }
    assert incomplete == {
        ("CAPUD-PPO", "high"),
        ("SA-D3QN", "high"),
    }
