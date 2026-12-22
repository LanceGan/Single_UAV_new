import math

import numpy as np
import pytest

from World import World
from final_launch_profiles_v15 import DRM_HO_V15_PROFILE
from journal.final_radio_maps import FinalRadioMaps
from simulation_protocol import PROTOCOL


def _paper_world():
    return World(
        length=PROTOCOL.world_length,
        width=PROTOCOL.world_length,
        uav_num=1,
        dist_max=PROTOCOL.world_speed_max,
        delta_t=PROTOCOL.delta_t_s,
        t=PROTOCOL.horizon_steps,
        uav_h=PROTOCOL.uav_altitude_m / 100.0,
        data_sizes=PROTOCOL.payloads("low"),
        outage_max_s=PROTOCOL.outage_budget_s,
        ini_loc=PROTOCOL.start_world,
        end_loc=PROTOCOL.end_world,
        users_name="results/datas/Users_8.txt",
        BS_loc=PROTOCOL.gbs_world,
        traverse_sequence=list(range(1, 9)),
        variant="paper_lookahead",
        map_neighborhood_steps=5,
        qos_enforcement="continue",
        bandwidth_mhz=PROTOCOL.bandwidth_mhz,
        protocol_mode="final",
    )


def test_final_radio_map_batch_queries_match_scalar_g2a():
    maps = FinalRadioMaps(PROTOCOL.map_directory)
    points = np.asarray(
        [[262.0, 265.0], [1000.0, 1000.0], [1900.0, 100.0]],
        dtype=float,
    )
    batch = maps.g2a_probability_batch(points)
    scalar = np.asarray([maps.g2a_probability(point) for point in points])
    np.testing.assert_allclose(batch, scalar, atol=1e-12)
    rates = maps.a2g_nominal_rate_mb_s_batch(points)
    assert rates.shape == (3,)
    assert np.all(rates >= 0.0)


def test_v15_drm_profile_uses_paper_12d_lookahead():
    profile = DRM_HO_V15_PROFILE
    assert profile.variant == "paper_lookahead"
    assert profile.state_dim == 12
    assert profile.map_neighborhood_steps == 5
    world = _paper_world()
    state, _ = world.reset()
    assert world.state_dim == 12
    assert state.shape == (12,)


def test_paper_lookahead_samples_eight_directions_and_five_points(monkeypatch):
    world = _paper_world()
    world.reset()
    queried = []

    def rates(points):
        queried.append(np.asarray(points, dtype=float).copy())
        return np.ones(len(points), dtype=float)

    def outages(points):
        return np.full(len(points), 0.1, dtype=float)

    monkeypatch.setattr(
        world.radio_maps,
        "a2g_nominal_rate_mb_s_batch",
        rates,
    )
    monkeypatch.setattr(
        world.radio_maps,
        "g2a_probability_batch",
        outages,
    )
    world.observe(world.target_loc)
    assert len(queried) == 1
    points = queried[0]
    assert points.shape == (8 * 5, 2)
    position_m = np.asarray([world.UAVs[0].x, world.UAVs[0].y]) * 100.0
    offsets = points - position_m
    directions = np.arange(8) * (2.0 * math.pi / 8.0)
    expected = np.stack(
        [
            np.column_stack(
                (
                    (np.arange(1, 6) * 2.0) * math.cos(angle),
                    (np.arange(1, 6) * 2.0) * math.sin(angle),
                )
            )
            for angle in directions
        ],
        axis=0,
    ).reshape(-1, 2)
    np.testing.assert_allclose(offsets, expected, atol=1e-12)


def test_paper_lookahead_scores_and_pending_data_gate(monkeypatch):
    world = _paper_world()
    world.reset()

    def outage_scores(points):
        values = np.ones(len(points), dtype=float) * 0.5
        values[5 * 5 : 6 * 5] = 0.01
        return values

    def rate_scores(points):
        values = np.ones(len(points), dtype=float) * 2.0
        values[3 * 5 : 4 * 5] = 3.0
        return values

    monkeypatch.setattr(
        world.radio_maps,
        "g2a_probability_batch",
        outage_scores,
    )
    monkeypatch.setattr(
        world.radio_maps,
        "a2g_nominal_rate_mb_s_batch",
        rate_scores,
    )
    initial = world.observe(world.target_loc)
    np.testing.assert_allclose(
        initial[8:10],
        [math.cos(5 * math.pi / 4), math.sin(5 * math.pi / 4)],
        atol=1e-12,
    )
    np.testing.assert_allclose(initial[10:12], [0.0, 0.0], atol=0.0)

    world.data_size = world.max_payload
    with_pending = world.observe(world.target_loc)
    np.testing.assert_allclose(
        with_pending[10:12],
        [math.cos(3 * math.pi / 4), math.sin(3 * math.pi / 4)],
        atol=1e-12,
    )


def test_paper_lookahead_excludes_directions_with_points_outside_area(
    monkeypatch,
):
    world = _paper_world()
    world.reset()
    world.UAVs[0].x = 0.02
    world.UAVs[0].y = 0.02
    queried = []

    def rates(points):
        queried.append(np.asarray(points, dtype=float).copy())
        return np.ones(len(points), dtype=float)

    monkeypatch.setattr(
        world.radio_maps,
        "a2g_nominal_rate_mb_s_batch",
        rates,
    )
    monkeypatch.setattr(
        world.radio_maps,
        "g2a_probability_batch",
        lambda points: np.zeros(len(points), dtype=float),
    )
    world.observe(world.target_loc)
    assert queried[0].shape == (3 * 5, 2)


def test_paper_lookahead_rejects_wrong_sample_count():
    with pytest.raises(ValueError, match="five samples"):
        World(
            length=PROTOCOL.world_length,
            width=PROTOCOL.world_length,
            uav_num=1,
            dist_max=PROTOCOL.world_speed_max,
            delta_t=PROTOCOL.delta_t_s,
            t=PROTOCOL.horizon_steps,
            uav_h=PROTOCOL.uav_altitude_m / 100.0,
            data_sizes=PROTOCOL.payloads("low"),
            outage_max_s=PROTOCOL.outage_budget_s,
            ini_loc=PROTOCOL.start_world,
            end_loc=PROTOCOL.end_world,
            users_name="results/datas/Users_8.txt",
            BS_loc=PROTOCOL.gbs_world,
            traverse_sequence=list(range(1, 9)),
            variant="paper_lookahead",
            map_neighborhood_steps=4,
            qos_enforcement="continue",
            bandwidth_mhz=PROTOCOL.bandwidth_mhz,
            protocol_mode="final",
        )
