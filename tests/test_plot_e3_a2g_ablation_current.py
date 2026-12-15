from pathlib import Path

import numpy as np

import plot_e3_a2g_ablation_current as plot


def test_current_a2g_ablation_has_six_exact_trajectory_records():
    records = plot.load_records()
    assert len(records) == 6
    assert {
        (record["level"], record["method"])
        for record in records
    } == {
        (level, method)
        for level in plot.LEVELS
        for method in ("A2G-aware", "A2G-blind")
    }
    for record in records:
        assert Path(record["trajectory_path"]).is_file()
        assert np.isfinite(record["mean_uplink_rate_mb_s"])


def test_priga_ablation_incomplete_trajectories():
    records = plot.load_records()
    incomplete = [
        (record["level"], record["method"])
        for record in records
        if not record["complete"]
    ]
    assert incomplete == [("high", "A2G-blind")]
