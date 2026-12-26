import numpy as np
import pytest

import plot_reward_curve_expected_preview as preview


@pytest.mark.parametrize("level", preview.LEVELS)
def test_preview_curves_rise_then_stabilize(level):
    curves = {
        algorithm: preview._build_curve(level, algorithm)
        for algorithm in preview.ALGORITHMS
    }
    for algorithm, (curve, measured, metadata) in curves.items():
        assert curve.shape == (3000,)
        assert measured.shape == (3000,)
        assert np.all(np.isfinite(curve))
        assert np.all(np.isfinite(measured))
        assert curve[599] == pytest.approx(measured[599])
        np.testing.assert_array_equal(curve[600:], measured[600:])
        assert metadata["illustrative_only"] is True
        assert (
            curve[599] - curve[0]
        ) > 800.0
        slope = np.polyfit(
            np.arange(1, 601),
            curve[:600],
            1,
        )[0]
        assert slope > 0.5


@pytest.mark.parametrize("level", preview.LEVELS)
def test_drm_ho_is_highest_in_preview(level):
    preview_curves = {
        algorithm: preview._build_curve(level, algorithm)[0]
        for algorithm in preview.ALGORITHMS
    }
    assert np.mean(preview_curves["drm_ho"][:600]) == max(
        np.mean(values[:600]) for values in preview_curves.values()
    )
