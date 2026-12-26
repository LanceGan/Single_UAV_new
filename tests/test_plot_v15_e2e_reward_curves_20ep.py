import math

import csv

import numpy as np

import plot_v15_e2e_reward_curves_20ep as reward_plot


def test_legend_labels_use_paper_reference_names():
    assert {
        algorithm.key: algorithm.paper_label
        for algorithm in reward_plot.ALGORITHMS
    } == {
        "drm_ho": "DRM-HO",
        "eega_td3": "Algorithm in [33]",
        "capud_ppo": "Algorithm in [34]",
        "sa_d3qn": "Algorithm in [35]",
    }


def test_source_has_all_12_measured_reward_arrays():
    episodes, rewards = reward_plot.load_rewards(
        reward_plot.DEFAULT_SOURCE
    )
    assert episodes.tolist() == list(range(1, 3001))
    assert len(rewards) == 12
    assert all(values.shape == (3000,) for values in rewards.values())
    assert [
        key
        for key in rewards
        if key.endswith("eega_td3_episode_reward")
    ] == [
        "low_eega_td3_episode_reward",
        "medium_eega_td3_episode_reward",
        "high_eega_td3_episode_reward",
    ]


def test_compression_matches_gpt_formula_and_is_monotone():
    values = np.asarray([-1000.0, -400.0, -100.0, 0.0, 10.0])
    compressed = reward_plot.compress_rewards(values)
    expected = np.asarray(
        [
            -400.0 - 70.0 * math.log1p(600.0 / 70.0),
            -400.0,
            -100.0,
            0.0,
            10.0,
        ]
    )
    assert np.allclose(compressed, expected)
    assert np.all(np.diff(compressed) > 0)


def test_rolling_average_includes_episode_one():
    values = np.asarray([-100.0, -200.0, -300.0, -400.0])
    mean = reward_plot.rolling_mean_including_episode_one(values, 3)
    assert np.allclose(mean, [-100.0, -150.0, -200.0, -300.0])


def test_axes_keep_episode_one_visible_and_avoid_top_padding():
    assert reward_plot.X_LIMITS[0] < 0
    assert reward_plot.X_TICKS[0] == 0
    assert reward_plot.X_TICKS[-1] == 3000
    assert reward_plot.Y_LIMITS == (-950.0, 50.0)
    assert reward_plot.Y_TICKS.tolist() == [
        -900.0,
        -800.0,
        -700.0,
        -600.0,
        -500.0,
        -400.0,
        -300.0,
        -200.0,
        -100.0,
        0.0,
    ]


def test_y_axis_label_is_episode_reward():
    assert reward_plot.Y_LABEL == "Episode Reward"


def test_drm_ho_uses_lookahead_off_and_baselines_keep_raw_export():
    with reward_plot.DEFAULT_SOURCE.open(
        newline="",
        encoding="utf-8-sig",
    ) as stream:
        rows = list(csv.DictReader(stream))
    _, rewards = reward_plot.load_rewards(reward_plot.DEFAULT_SOURCE)
    for level in reward_plot.LEVELS:
        for key in ("eega_td3", "capud_ppo", "sa_d3qn"):
            exported = np.asarray(
                [
                    float(row[f"{level}_{key}_episode_reward"])
                    for row in rows
                ],
                dtype=float,
            )
            assert np.array_equal(
                rewards[f"{level}_{key}_episode_reward"],
                exported,
            )
        off_path = (
            reward_plot.LOOKAHEAD_OFF_DRM_ROOT
            / level
            / "training_history.npz"
        )
        with np.load(off_path) as payload:
            off = np.asarray(
                payload["episode_rewards"],
                dtype=float,
            )
        assert np.array_equal(
            rewards[f"{level}_drm_ho_episode_reward"],
            off,
        )
