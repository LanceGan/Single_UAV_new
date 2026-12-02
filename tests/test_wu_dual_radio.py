import numpy as np
import pytest

from journal.final_radio_maps import FinalRadioMaps
from journal.radio_map_v6 import fading_bank
from simulation_protocol import PROTOCOL
from wu_dual_radio import WuMapSettings, WuRadioMaps


def test_wu_map_uses_minimum_fading_rsrp_and_paired_cop():
    final = FinalRadioMaps(PROTOCOL.map_directory)
    settings = WuMapSettings(samples=128, fading_seed=17)
    maps = WuRadioMaps(final, settings)
    ray, rician = fading_bank(
        settings.samples,
        12,
        PROTOCOL.rician_k_db,
        np.random.SeedSequence([settings.fading_seed, 0]),
    )
    expected_sector_rsrp = final.bundle.g2a["sector_mean_received_power_w"] * np.where(
        final.bundle.g2a["sector_los"],
        np.min(rician, axis=0)[None, None, :],
        np.min(ray, axis=0)[None, None, :],
    )
    expected_rsrp = 10 * np.log10(expected_sector_rsrp * 1000 + 1e-300)
    np.testing.assert_allclose(maps.sector_rsrp_dbm, expected_rsrp)
    selected = np.argmax(expected_rsrp, axis=2)
    np.testing.assert_array_equal(maps.selected_sector, selected)
    np.testing.assert_allclose(
        maps.cop,
        np.take_along_axis(
            final.bundle.g2a["sector_outage_evaluation"],
            selected[..., None],
            axis=2,
        )[..., 0],
    )


def test_wu_map_uses_minimum_not_maximum_rsrp():
    final = FinalRadioMaps(PROTOCOL.map_directory)
    maps = WuRadioMaps(final, WuMapSettings(samples=32, fading_seed=2))
    # The selected worst-case RSRP cannot exceed the best sector mean power,
    # and a maximum-fading interpretation would nearly always be optimistic.
    mean_best = 10 * np.log10(
        final.bundle.g2a["sector_mean_received_power_w"].max(axis=2) * 1000
    )
    assert np.all(maps.rsrp_dbm <= mean_best + 1e-10)


def test_wu_query_and_passability_contract():
    maps = WuRadioMaps.from_directory(
        PROTOCOL.map_directory,
        WuMapSettings(samples=32, p_threshold_dbm=-100.0, cop_threshold=1.0),
    )
    query = maps.query(PROTOCOL.start_xy_m)
    assert -200.0 < query.rsrp_dbm < 100.0
    assert 0.0 <= query.cop <= 1.0
    assert 0 <= query.sector < 12
    assert query.passable == (
        query.rsrp_dbm >= -100.0 and query.cop <= 1.0
    )


def test_dual_quality_association_keeps_rsrp_and_minimizes_paired_cop():
    final = FinalRadioMaps(PROTOCOL.map_directory)
    maps = WuRadioMaps(
        final,
        WuMapSettings(
            samples=32,
            fading_seed=2,
            p_threshold_dbm=-84.0,
            association="dual_quality",
        ),
    )
    valid = maps.sector_rsrp_dbm >= -84.0
    assert np.all(np.take_along_axis(
        maps.sector_rsrp_dbm,
        maps.selected_sector[..., None],
        axis=2,
    )[..., 0] >= -84.0)
    selected_cop = maps.cop
    minimum_valid_cop = np.min(
        np.where(valid, maps.sector_cop, np.inf), axis=2
    )
    assert np.all(selected_cop <= minimum_valid_cop + 1e-12)
