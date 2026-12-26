import math
import json
from pathlib import Path

import numpy as np
import pytest

from World import World
from simulation_protocol import PROTOCOL


def _final_world(
    *,
    total_steps=100,
    acceptance_radius_override_m=None,
    arrival_mode="segment",
    allow_incomplete_inspection_progress=False,
):
    return World(
        length=PROTOCOL.world_length,
        width=PROTOCOL.world_length,
        uav_num=1,
        dist_max=PROTOCOL.world_speed_max,
        delta_t=PROTOCOL.delta_t_s,
        t=total_steps,
        data_sizes=PROTOCOL.payloads("low"),
        outage_max_s=PROTOCOL.outage_budget_s,
        ini_loc=PROTOCOL.start_world,
        end_loc=PROTOCOL.end_world,
        users_name="results/datas/Users_8.txt",
        BS_loc=PROTOCOL.gbs_world,
        traverse_sequence=list(range(1, 9)),
        outage_probability_threshold=PROTOCOL.outage_probability_threshold,
        qos_enforcement="continue",
        bandwidth_mhz=PROTOCOL.bandwidth_mhz,
        protocol_mode="final",
        acceptance_radius_override_m=acceptance_radius_override_m,
        arrival_mode=arrival_mode,
        allow_incomplete_inspection_progress=allow_incomplete_inspection_progress,
    )


def test_frozen_protocol_values_and_payload_conservation():
    assert PROTOCOL.delta_t_s == 0.1
    assert PROTOCOL.horizon_steps == 10000
    assert PROTOCOL.mission_horizon_s == 1000.0
    assert PROTOCOL.speed_max_mps == 20.0
    assert PROTOCOL.world_speed_max == 0.02
    assert PROTOCOL.acceptance_radius_m == 10.0
    assert PROTOCOL.arrival_mode == "endpoint"
    assert PROTOCOL.outage_budget_s == 5.0
    assert PROTOCOL.g2a_sinr_threshold_db == 0.0
    assert PROTOCOL.downtilt_deg == 12.0
    assert PROTOCOL.bandwidth_mhz == 2.0
    assert PROTOCOL.g2a_noise_dbm == pytest.approx(-101.9897)
    assert PROTOCOL.a2g_noise_dbm == pytest.approx(-105.9897)
    assert len(PROTOCOL.inspection_xy_m) == 8
    assert [PROTOCOL.payloads(level).sum() for level in ("low", "medium", "high")] == [
        300.0,
        700.0,
        1000.0,
    ]
    assert PROTOCOL.payloads("low").tolist() == [
        42.0,
        57.0,
        25.0,
        34.0,
        44.0,
        23.0,
        39.0,
        36.0,
    ]
    assert PROTOCOL.payloads("medium").tolist() == [
        92.0,
        97.0,
        108.0,
        94.0,
        80.0,
        71.0,
        75.0,
        83.0,
    ]
    assert not np.allclose(
        PROTOCOL.payloads("medium"),
        2.0 * PROTOCOL.payloads("low"),
    )
    assert PROTOCOL.payloads("high").tolist() == [
        102.0,
        108.0,
        147.0,
        138.0,
        132.0,
        118.0,
        127.0,
        128.0,
    ]


def test_speed_aware_progress_penalizes_floor_speed():
    slow_world = _final_world()
    slow_world.PROGRESS_WEIGHT = 4.0
    slow_world.PROGRESS_SPEED_WEIGHT = 1.0
    slow_world.get_reward(0.0, 1.0, False, speed_mps=10.0)

    fast_world = _final_world()
    fast_world.PROGRESS_WEIGHT = 4.0
    fast_world.PROGRESS_SPEED_WEIGHT = 1.0
    fast_world.get_reward(0.0, 1.0, False, speed_mps=20.0)

    slow_progress = slow_world.reward_summary()["progress"]
    fast_progress = fast_world.reward_summary()["progress"]
    assert fast_progress == pytest.approx(2.0 * slow_progress)


def test_medium_payloads_are_independent_of_low_and_high_profiles():
    low = PROTOCOL.payloads("low")
    medium = PROTOCOL.payloads("medium")
    high = PROTOCOL.payloads("high")

    assert not np.allclose(medium, 2.0 * low)
    assert not np.array_equal(medium, high)
    assert set(np.argsort(medium)[-3:]) != set(np.argsort(high)[-3:])


def test_final_qos_violation_uses_its_dedicated_penalty(monkeypatch):
    world = _final_world()
    world.INFEASIBLE_PENALTY = 200000.0
    world.QOS_VIOLATION_PENALTY = 100000.0
    state, _ = world.reset()
    world.current_contiguous_outage_s = world.outage_max_s + 1.0
    monkeypatch.setattr(
        world,
        "get_g2a_outage_probability",
        lambda _location: 1.0,
    )

    world.step_inside(np.zeros(2), state, 0)

    assert world.qos_violated
    assert world.reward_summary()["qos"] == pytest.approx(
        -world.QOS_VIOLATION_PENALTY * world.REWARD_SCALE
    )


def test_radio_map_config_cannot_drift_from_canonical_protocol():
    config_path = (
        Path(__file__).resolve().parents[1]
        / "configs"
        / "radio_map_v6_b2_dense.json"
    )
    config = json.loads(config_path.read_text(encoding="utf-8"))
    assert config["area_m"] == PROTOCOL.area_m
    assert config["grid_m"] == PROTOCOL.map_resolution_m
    assert config["uav_height_m"] == PROTOCOL.uav_altitude_m
    assert config["bs_height_m"] == PROTOCOL.gbs_height_m
    assert config["fc_dl_ghz"] == PROTOCOL.carrier_frequency_ghz
    assert config["fc_ul_ghz"] == PROTOCOL.carrier_frequency_ghz
    assert config["bandwidth_dl_hz"] == PROTOCOL.bandwidth_mhz * 1e6
    assert config["bandwidth_ul_hz"] == PROTOCOL.bandwidth_mhz * 1e6
    assert config["sinr_threshold_db"] == PROTOCOL.g2a_sinr_threshold_db
    assert config["downtilt_deg"] == PROTOCOL.downtilt_deg
    assert config["rician_k_db"] == PROTOCOL.rician_k_db
    assert config["samples"] == PROTOCOL.map_pilot_samples
    assert config["building_seed"] == PROTOCOL.building_seed
    assert config["building_fraction"] == 0.25
    assert config["building_density_km2"] == 150
    assert config["building_min_m"] == 10.0
    assert config["building_max_m"] == 70.0


def test_final_action_is_speed_then_absolute_heading_and_moves_two_metres():
    world = _final_world()
    state, step = world.reset()
    start = np.asarray([world.UAVs[0].x, world.UAVs[0].y])
    state, _, _, step, _ = world.step_inside(
        np.asarray([PROTOCOL.speed_max_mps, 0.0]), state, step
    )
    end = np.asarray([world.UAVs[0].x, world.UAVs[0].y])
    assert step == 1
    assert np.linalg.norm(end - start) == pytest.approx(0.02)
    assert state.shape == (8,)


def test_segment_disk_arrival_uses_closest_point_not_only_endpoint():
    start = np.asarray([0.0, 0.0])
    end = np.asarray([0.1, 0.0])
    center = np.asarray([0.05, 0.04])
    assert World._segment_disk_distance(start, end, center) == pytest.approx(0.04)


def test_endpoint_arrival_rejects_segment_crossing_when_endpoint_is_outside():
    world = _final_world(
        acceptance_radius_override_m=0.5,
        arrival_mode="endpoint",
    )
    state, step = world.reset()
    target = np.asarray([1.0, 1.0])
    world.target_loc = target
    world.UAVs[0].x, world.UAVs[0].y = target - np.asarray([0.01, 0.0])
    world.transmit = True

    _, _, done, _, _ = world.step_inside([20.0, 0.0], state, step)

    assert not done
    assert world.Traverse_order == 0
    assert np.linalg.norm(
        np.asarray([world.UAVs[0].x, world.UAVs[0].y]) - target
    ) > world.distance


def test_endpoint_arrival_accepts_endpoint_inside_acceptance_radius():
    world = _final_world(
        acceptance_radius_override_m=3.0,
        arrival_mode="endpoint",
    )
    state, step = world.reset()
    target = np.asarray([1.0, 1.0])
    world.target_loc = target
    world.UAVs[0].x, world.UAVs[0].y = target - np.asarray([0.01, 0.0])
    world.transmit = True

    _, _, done, _, _ = world.step_inside([20.0, 0.0], state, step)

    assert not done
    assert world.Traverse_order == 1
    assert np.linalg.norm(
        np.asarray([world.UAVs[0].x, world.UAVs[0].y]) - target
    ) <= world.distance


def _force_final_endpoint(world, *, max_contiguous_outage_s):
    state, step = world.reset()
    world.Traverse_order = len(world.Traverse)
    world.target_loc = np.asarray(world.end_loc, dtype=float)
    world.UAVs[0].x, world.UAVs[0].y = world.end_loc
    world.transmit = True
    world.data_size = 0.0
    world.current_payload = 0.0
    world.max_contiguous_outage_s = float(max_contiguous_outage_s)
    world.qos_violated = world.max_contiguous_outage_s > world.outage_max_s
    return state, step


def test_feasible_complete_mission_gets_conditional_bonus(monkeypatch):
    world = _final_world()
    state, step = _force_final_endpoint(
        world,
        max_contiguous_outage_s=PROTOCOL.outage_budget_s,
    )
    monkeypatch.setattr(
        world,
        "get_g2a_outage_probability",
        lambda _location: 0.0,
    )

    _, _, done, _, terminal = world.step_inside(
        np.asarray([0.0, 0.0]),
        state,
        step,
    )

    assert done and terminal
    terms = world.reward_summary()
    assert terms["completion"] == pytest.approx(2.0)
    assert terms["feasible_completion"] == pytest.approx(20.0)
    assert terms["infeasible_completion"] == 0.0


def test_complete_mission_with_qos_violation_gets_conditional_penalty(
    monkeypatch,
):
    world = _final_world()
    state, step = _force_final_endpoint(
        world,
        max_contiguous_outage_s=PROTOCOL.outage_budget_s + 0.1,
    )
    monkeypatch.setattr(
        world,
        "get_g2a_outage_probability",
        lambda _location: 0.0,
    )

    _, _, done, _, terminal = world.step_inside(
        np.asarray([0.0, 0.0]),
        state,
        step,
    )

    assert done and terminal
    terms = world.reward_summary()
    assert terms["completion"] == pytest.approx(2.0)
    assert terms["feasible_completion"] == 0.0
    assert terms["infeasible_completion"] == pytest.approx(-20.0)


def test_contiguous_outage_is_probability_weighted_and_resets_on_recovery():
    world = _final_world()
    state, step = world.reset()
    probabilities = iter((0.8, 0.6, 0.4))
    world.get_g2a_outage_probability = lambda location: next(probabilities)

    state, _, _, step, _ = world.step_inside([20.0, 0.0], state, step)
    assert world.current_contiguous_outage_s == pytest.approx(
        0.8 * PROTOCOL.delta_t_s
    )
    state, _, _, step, _ = world.step_inside([20.0, 0.0], state, step)
    assert world.current_contiguous_outage_s == pytest.approx(
        1.4 * PROTOCOL.delta_t_s
    )
    state, _, _, step, _ = world.step_inside([20.0, 0.0], state, step)
    assert world.current_contiguous_outage_s == 0.0
    assert world.max_contiguous_outage_s == pytest.approx(
        1.4 * PROTOCOL.delta_t_s
    )
    # The cumulative probability integral remains a separate diagnostic.
    assert world.out_time == pytest.approx((0.8 + 0.6 + 0.4) * PROTOCOL.delta_t_s)


def test_final_boundary_margin_penalizes_flight_near_map_edge():
    world = _final_world()
    state, step = world.reset()
    world.UAVs[0].x = 0.1  # 10 m from the map boundary.
    world.UAVs[0].y = 10.0
    state, _, _, _, _ = world.step_inside(
        np.asarray([10.0, math.pi / 2.0]),
        state,
        step,
    )

    assert world._boundary_soft_penalty_s < 0.0
    assert world.reward_summary()["boundary"] < 0.0


def test_final_out_of_bounds_penalty_is_materially_strong():
    world = _final_world()
    state, step = world.reset()
    world.UAVs[0].x = 0.001
    world.UAVs[0].y = 10.0
    state, _, _, _, _ = world.step_inside(
        np.asarray([20.0, math.pi]),
        state,
        step,
    )

    assert world.fa == 1
    assert world.reward_summary()["boundary"] < -0.05


def test_upload_uses_instantaneous_rate_and_never_exceeds_remaining_payload():
    world = _final_world()
    state, step = world.reset()
    world.transmit = False
    world.data_size = 100.0
    world.current_payload = 100.0
    _, _, _, _, _ = world.step_inside([20.0, -math.pi / 2.0], state, step)
    assert 0.0 <= world.last_uploaded_data <= 100.0
    assert world.last_uploaded_data <= world.data_rate * PROTOCOL.delta_t_s + 1e-12
    assert world.last_upload_selected_sector is not None


def test_full_speed_progress_reward_matches_time_slot_scale():
    world = _final_world()
    reward = world.get_reward(
        0.0,
        PROTOCOL.speed_max_mps * PROTOCOL.delta_t_s,
        False,
    )

    expected_progress = (
        world.PROGRESS_WEIGHT * PROTOCOL.delta_t_s * world.REWARD_SCALE
    )
    expected_time = (
        -PROTOCOL.delta_t_s
        * 2.0
        * world.objective_w1
        * world.REWARD_SCALE
    )
    assert reward == pytest.approx(expected_progress + expected_time)


def test_signed_progress_cancels_forward_backward_cycle():
    world = _final_world(
        acceptance_radius_override_m=10.0,
        arrival_mode="endpoint",
    )
    state, step = world.reset()
    world.target_loc = np.asarray([2.0, 1.0])
    world.UAVs[0].x, world.UAVs[0].y = 1.0, 1.0
    world.transmit = True

    state, _, done, step, _ = world.step_inside([20.0, 0.0], state, step)
    assert not done
    forward_progress = world.reward_term_totals["progress"]
    state, _, done, step, _ = world.step_inside(
        [20.0, math.pi],
        state,
        step,
    )
    assert not done

    total_progress = world.reward_term_totals["progress"]
    assert forward_progress > 0.0
    assert total_progress == pytest.approx(0.0, abs=1e-12)


def test_signed_progress_penalizes_motion_away_from_target():
    world = _final_world(
        acceptance_radius_override_m=10.0,
        arrival_mode="endpoint",
    )
    state, step = world.reset()
    world.target_loc = np.asarray([2.0, 1.0])
    world.UAVs[0].x, world.UAVs[0].y = 1.0, 1.0
    world.transmit = True

    _, _, _, _, _ = world.step_inside([20.0, math.pi], state, step)

    assert world.reward_term_totals["progress"] < 0.0


def test_final_budget_override_requires_explicit_opt_in():
    kwargs = dict(
        length=PROTOCOL.world_length,
        width=PROTOCOL.world_length,
        uav_num=1,
        dist_max=PROTOCOL.world_speed_max,
        delta_t=PROTOCOL.delta_t_s,
        t=100,
        data_sizes=PROTOCOL.payloads("low"),
        ini_loc=PROTOCOL.start_world,
        end_loc=PROTOCOL.end_world,
        users_name="results/datas/Users_8.txt",
        BS_loc=PROTOCOL.gbs_world,
        traverse_sequence=list(range(1, 9)),
        outage_probability_threshold=PROTOCOL.outage_probability_threshold,
        qos_enforcement="continue",
        bandwidth_mhz=PROTOCOL.bandwidth_mhz,
        protocol_mode="final",
    )

    with pytest.raises(ValueError, match="outage budget"):
        World(outage_max_s=3.0, **kwargs)

    world = World(
        outage_max_s=3.0,
        allow_budget_override=True,
        **kwargs,
    )
    assert world.outage_max_s == pytest.approx(3.0)


def test_final_world_can_use_explicit_g2a_sector_override():
    world = _final_world()
    state, _ = world.reset()
    location = state[:2].reshape(1, 2)
    location_m = location.ravel() * 100.0
    sector = 3

    world.set_g2a_sector_override(sector)
    expected = world.radio_maps.g2a_sector_probability(location_m, sector)
    assert world.get_g2a_outage_probability(location) == pytest.approx(expected)

    world.set_g2a_sector_override(None)
    assert world.get_g2a_outage_probability(location) == pytest.approx(
        world.radio_maps.g2a_probability(location_m)
    )


def test_final_world_can_carry_pending_upload_to_next_inspection_point():
    world = _final_world(
        allow_incomplete_inspection_progress=True,
    )
    state, step = world.reset()
    world.distance = 100.0
    world.UAVs[0].x, world.UAVs[0].y = map(float, world.target_loc)
    world.transmit = False
    world.data_size = 10.0
    world.current_payload = 10.0

    _, _, done, _, terminal = world.step_inside(
        np.zeros(2),
        state,
        step,
    )

    assert not done and not terminal
    assert world.Traverse_order == 1
    assert world.data_size == pytest.approx(
        10.0
        + PROTOCOL.payloads("low")[0]
        - world.last_uploaded_data
    )
