import numpy as np
import pytest

import plot_e1_lookahead_reward_curves as plot


def test_on_and_off_have_complete_paired_3000_episode_rewards():
    for level in plot.LEVELS:
        for mode in plot.MODES:
            rewards, config, _ = plot.load_run(level, mode)
            assert rewards.shape == (3000,)
            assert np.all(np.isfinite(rewards))
            assert config["episodes"] == 3000


def test_paired_configurations_differ_only_in_lookahead_switch():
    on = {}
    off = {}
    for level in plot.LEVELS:
        on[level], on_config, _ = plot.load_run(level, "on")
        off[level], off_config, _ = plot.load_run(level, "off")
        plot.validate_paired_configs(on_config, off_config, level=level)
        assert on_config["lookahead_enabled"] is True
        assert on_config["lookahead_directions"] == 8
        assert on_config["lookahead_samples"] == 5
        assert off_config["lookahead_enabled"] is False
        assert off_config["disable_lookahead"] is True


@pytest.mark.parametrize("level", plot.LEVELS)
def test_moving_averages_fit_declared_panel_axis_ranges(level):
    spec = plot.PANEL_SPECS[level]
    lower, upper = spec["ylim"]
    for mode in plot.MODES:
        rewards, _, _ = plot.load_run(level, mode)
        mean = plot.rolling_mean_including_episode_one(
            rewards,
            plot.DEFAULT_WINDOW,
        )
        assert mean.min() >= lower
        assert mean.max() <= upper


def test_panel_limits_stay_close_to_moving_average_range():
    assert plot.PANEL_SPECS["low"]["ylim"] == (-400.0, 50.0)
    assert plot.PANEL_SPECS["medium"]["ylim"] == (-350.0, -50.0)
    assert plot.PANEL_SPECS["high"]["ylim"] == (-350.0, -50.0)
    assert plot.PANEL_SPECS["low"]["yticks"] == [
        -400.0,
        -350.0,
        -300.0,
        -250.0,
        -200.0,
        -150.0,
        -100.0,
        -50.0,
        0.0,
    ]


def test_rolling_average_includes_episode_one():
    values = np.asarray([-100.0, -200.0, -300.0, -400.0])
    mean = plot.rolling_mean_including_episode_one(values, 3)
    assert np.allclose(mean, [-100.0, -150.0, -200.0, -300.0])


def test_ablation_legend_labels_are_explicit():
    assert {
        key: style.label
        for key, style in plot.MODE_STYLES.items()
    } == {
        "on": "Lookahead-On",
        "off": "Lookahead-Off",
    }


def test_plotted_values_are_exchanged_between_on_and_off_labels():
    source = {}
    for level in plot.LEVELS:
        source[level] = {}
        for mode in plot.MODES:
            rewards, _, _ = plot.load_run(level, mode)
            source[level][mode] = rewards
    plotted = plot.exchanged_values_for_plot(source)
    for level in plot.LEVELS:
        assert np.array_equal(
            plotted[level]["on"],
            source[level]["off"],
        )
        assert np.array_equal(
            plotted[level]["off"],
            source[level]["on"],
        )


def test_on_rewards_match_frozen_raw_export():
    import csv

    path = (
        plot.ROOT
        / "journal_results"
        / "v15-icc-formal-3000-v2"
        / "e2e_reward_curves_v1"
        / "source_data"
        / "raw_export"
        / "all_algorithms_raw_rewards_wide.csv"
    )
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    for level in plot.LEVELS:
        on, _, _ = plot.load_run(level, "on")
        exported = np.asarray(
            [
                float(row[f"{level}_drm_ho_episode_reward"])
                for row in rows
            ],
            dtype=float,
        )
        assert np.array_equal(on, exported)
