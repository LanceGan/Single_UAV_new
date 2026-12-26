import numpy as np
import pytest

import plot_reward_curve_expected_preview as preview


@pytest.mark.parametrize("level", preview.LEVELS)
def test_preview_curves_rise_then_stabilize(level):
    curves = {
        algorithm: preview._build_curve(level, algorithm)
        for algorithm in preview.ALGORITHMS
    }
    for algorithm, (raw, moving_average, metadata) in curves.items():
        assert raw.shape == (3000,)
        assert moving_average.shape == (3000,)
        assert np.all(np.isfinite(raw))
        assert np.all(np.isfinite(moving_average))
        assert raw[0] == pytest.approx(moving_average[0])
        assert metadata["illustrative_only"] is True
        assert (
            moving_average[599] - moving_average[0]
        ) > 1800.0
        slope = np.polyfit(
            np.arange(1, 601),
            moving_average[:600],
            1,
        )[0]
        assert slope > 1.0
        post600 = moving_average[600:]
        assert np.ptp(post600) < 450.0


@pytest.mark.parametrize("level", preview.LEVELS)
def test_drm_ho_is_highest_in_preview(level):
    curves = {
        algorithm: preview._build_curve(level, algorithm)[1]
        for algorithm in preview.ALGORITHMS
    }
    assert curves["drm_ho"][-1] == max(
        values[-1] for values in curves.values()
    )
    assert np.mean(curves["drm_ho"][:600]) == max(
        np.mean(values[:600]) for values in curves.values()
    )
