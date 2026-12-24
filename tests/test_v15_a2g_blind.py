import json
import math

import numpy as np

from World import World
from evaluate_policy import (
    PAPER_LOOKAHEAD_A2G_BLIND_STATE_SCHEMA,
    _build_world,
    _map_hashes,
    load_run_context,
)
from final_launch_profiles_v15 import (
    DRM_HO_V15_A2G_BLIND_PROFILE,
    DRM_HO_V15_PROFILE,
)
from lookahead_ablation_profiles import (
    DATA_LEVELS,
    FROZEN_PRIGA_ORDERS,
)
import run_v15_a2g_ablation as runner
from simulation_protocol import PROTOCOL


def _paper_world(**overrides):
    options = dict(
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
    options.update(overrides)
    return World(**options)


def test_v15_blind_profile_preserves_12d_architecture_and_g2a_controls():
    aware = DRM_HO_V15_PROFILE
    blind = DRM_HO_V15_A2G_BLIND_PROFILE
    assert blind.a2g_blind is True
    assert blind.variant == "paper_lookahead"
    assert blind.state_dim == aware.state_dim == 12
    assert blind.map_neighborhood_steps == 5
    assert blind.a2g_potential_weight == 0.0
    assert blind.a2g_upload_margin_weight == 0.0
    assert blind.a2g_upload_slowdown_speed_mps == 0.0
    assert blind.upload_rate_weight == 0.0
    assert blind.upload_delay_weight == aware.upload_delay_weight == 10.0
    for key in (
        "heading_representation",
        "heading_residual_limit_deg",
        "navigation_speed_floor_mps",
        "exploration_angle_start_rad",
        "exploration_angle_end_rad",
        "exploration_speed_start_mps",
        "exploration_speed_end_mps",
    ):
        assert getattr(blind, key) == getattr(aware, key)


def test_blind_paper_lookahead_zeros_a2g_features_and_skips_a2g_query(
    monkeypatch,
):
    world = _paper_world(a2g_blind=True)

    def g2a_scores(points):
        values = np.ones(len(points), dtype=float)
        values[2 * 5 : 3 * 5] = 0.01
        return values

    def forbidden_a2g_query(points):
        raise AssertionError("A2G-blind lookahead must not query the A2G map")

    monkeypatch.setattr(
        world.radio_maps,
        "g2a_probability_batch",
        g2a_scores,
    )
    monkeypatch.setattr(
        world.radio_maps,
        "a2g_nominal_rate_mb_s_batch",
        forbidden_a2g_query,
    )
    state, _ = world.reset()
    world.data_size = world.max_payload
    state = world.observe(world.target_loc)

    assert world.state_dim == 12
    assert state.shape == (12,)
    assert state[6] == 0.0
    assert state[7] > 0.0
    np.testing.assert_allclose(
        state[8:10],
        [math.cos(math.pi / 2.0), math.sin(math.pi / 2.0)],
        atol=1e-12,
    )
    np.testing.assert_array_equal(state[10:12], np.zeros(2))
    assert world.lookahead_query_count == 2
    assert world.last_lookahead_stats["a2g_map_queried"] is False


def test_blind_paper_lookahead_run_context_round_trips(tmp_path):
    config = {
        "algorithm": "td3_bc",
        "data_level": "low",
        "episodes": 100,
        "map_hashes": _map_hashes("final"),
        "net_width": 256,
        "order": list(range(1, 9)),
        "outage_max_s": PROTOCOL.outage_budget_s,
        "payloads_mb": PROTOCOL.payloads("low").tolist(),
        "state_dim": 12,
        "qos_constraint": "max_contiguous_outage",
        "uav_h": PROTOCOL.uav_altitude_m / 100.0,
        "variant": "paper_lookahead",
        "a2g_blind": True,
        "map_neighborhood_steps": 5,
        "lookahead_enabled": True,
        "lookahead_directions": 8,
        "lookahead_samples": 5,
        "state_schema": PAPER_LOOKAHEAD_A2G_BLIND_STATE_SCHEMA,
        "total_steps": PROTOCOL.horizon_steps,
        "qos_enforcement": "continue",
        "outage_probability_threshold": (
            PROTOCOL.outage_probability_threshold
        ),
        "protocol_mode": "final",
        "protocol_version": PROTOCOL.version,
        "protocol": PROTOCOL.as_dict(),
        "delta_t_s": PROTOCOL.delta_t_s,
        "dist_max": PROTOCOL.world_speed_max,
        "bandwidth_mhz": PROTOCOL.bandwidth_mhz,
    }
    (tmp_path / "run_config.json").write_text(
        json.dumps(config),
        encoding="utf-8",
    )

    context = load_run_context(tmp_path)
    world = _build_world(context)

    assert context.a2g_blind is True
    assert context.state_dim == 12
    assert context.lookahead_enabled is True
    assert world.state_dim == 12
    assert world.a2g_blind is True
    assert world.paper_lookahead is True


def test_v15_a2g_blind_runner_builds_three_matched_short_jobs(tmp_path):
    jobs = runner.build_jobs(output_root=tmp_path)
    assert [job.level for job in jobs] == list(DATA_LEVELS)
    assert all(job.episodes == 100 for job in jobs)
    for job in jobs:
        assert job.order == FROZEN_PRIGA_ORDERS[job.level]
        command = list(job.command)
        assert "--a2g_blind" in command
        assert command[command.index("--variant") + 1] == "paper_lookahead"
        assert command[command.index("--map_neighborhood_steps") + 1] == "5"
        assert command[command.index("--a2g_potential_weight") + 1] == "0"
        assert command[command.index("--a2g_upload_margin_weight") + 1] == "0"
        assert command[command.index("--upload_rate_weight") + 1] == "0"
        assert command[command.index("--upload_delay_weight") + 1] == "10"

    manifest = runner.build_manifest(jobs, device="cpu")
    assert manifest["episodes"] == 100
    assert manifest["levels"] == list(DATA_LEVELS)
    assert manifest["blind_profile"]["a2g_blind"] is True
    assert len(manifest["jobs"]) == 3
