import json
import math
import os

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
_previous_protocol_version = os.environ.get(
    "SIMULATION_PROTOCOL_VERSION"
)
import evaluate_v15_a2g_blind_formal as formal_eval
if _previous_protocol_version is None:
    os.environ.pop("SIMULATION_PROTOCOL_VERSION", None)
else:
    os.environ["SIMULATION_PROTOCOL_VERSION"] = _previous_protocol_version
import run_v15_a2g_ablation as runner
from simulation_protocol import PROTOCOL as RUNTIME_PROTOCOL
from simulation_protocol_v15 import PROTOCOL_V15
from simulation_protocol_v17 import PROTOCOL_V17


def _paper_world(**overrides):
    options = dict(
        length=RUNTIME_PROTOCOL.world_length,
        width=RUNTIME_PROTOCOL.world_length,
        uav_num=1,
        dist_max=RUNTIME_PROTOCOL.world_speed_max,
        delta_t=RUNTIME_PROTOCOL.delta_t_s,
        t=RUNTIME_PROTOCOL.horizon_steps,
        uav_h=RUNTIME_PROTOCOL.uav_altitude_m / 100.0,
        data_sizes=RUNTIME_PROTOCOL.payloads("low"),
        outage_max_s=RUNTIME_PROTOCOL.outage_budget_s,
        ini_loc=RUNTIME_PROTOCOL.start_world,
        end_loc=RUNTIME_PROTOCOL.end_world,
        users_name="results/datas/Users_8.txt",
        BS_loc=RUNTIME_PROTOCOL.gbs_world,
        traverse_sequence=list(range(1, 9)),
        variant="paper_lookahead",
        map_neighborhood_steps=5,
        qos_enforcement="continue",
        bandwidth_mhz=RUNTIME_PROTOCOL.bandwidth_mhz,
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
        "outage_max_s": RUNTIME_PROTOCOL.outage_budget_s,
        "payloads_mb": RUNTIME_PROTOCOL.payloads("low").tolist(),
        "state_dim": 12,
        "qos_constraint": "max_contiguous_outage",
        "uav_h": RUNTIME_PROTOCOL.uav_altitude_m / 100.0,
        "variant": "paper_lookahead",
        "a2g_blind": True,
        "map_neighborhood_steps": 5,
        "lookahead_enabled": True,
        "lookahead_directions": 8,
        "lookahead_samples": 5,
        "state_schema": PAPER_LOOKAHEAD_A2G_BLIND_STATE_SCHEMA,
        "total_steps": RUNTIME_PROTOCOL.horizon_steps,
        "qos_enforcement": "continue",
        "outage_probability_threshold": (
            RUNTIME_PROTOCOL.outage_probability_threshold
        ),
        "protocol_mode": "final",
        "protocol_version": RUNTIME_PROTOCOL.version,
        "protocol": RUNTIME_PROTOCOL.as_dict(),
        "delta_t_s": RUNTIME_PROTOCOL.delta_t_s,
        "dist_max": RUNTIME_PROTOCOL.world_speed_max,
        "bandwidth_mhz": RUNTIME_PROTOCOL.bandwidth_mhz,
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


def test_halfstep_training_context_uses_0p5s_policy_interval(
    tmp_path,
    monkeypatch,
):
    config = {
        "algorithm": "td3_bc",
        "data_level": "low",
        "episodes": 3000,
        "map_hashes": _map_hashes("final"),
        "net_width": 256,
        "order": list(FROZEN_PRIGA_ORDERS["low"]),
        "outage_max_s": PROTOCOL_V17.outage_budget_s,
        "payloads_mb": PROTOCOL_V17.payloads("low").tolist(),
        "state_dim": 12,
        "qos_constraint": "max_contiguous_outage",
        "uav_h": PROTOCOL_V17.uav_altitude_m / 100.0,
        "variant": "paper_lookahead",
        "a2g_blind": True,
        "map_neighborhood_steps": 5,
        "lookahead_enabled": True,
        "lookahead_directions": 8,
        "lookahead_samples": 5,
        "state_schema": PAPER_LOOKAHEAD_A2G_BLIND_STATE_SCHEMA,
        "total_steps": PROTOCOL_V17.horizon_steps,
        "qos_enforcement": "continue",
        "outage_probability_threshold": (
            PROTOCOL_V17.outage_probability_threshold
        ),
        "protocol_mode": "final",
        "protocol_version": PROTOCOL_V17.version,
        "protocol": PROTOCOL_V17.as_dict(),
        "delta_t_s": PROTOCOL_V17.delta_t_s,
        "dist_max": PROTOCOL_V17.world_speed_max,
        "bandwidth_mhz": PROTOCOL_V17.bandwidth_mhz,
    }
    (tmp_path / "run_config.json").write_text(
        json.dumps(config),
        encoding="utf-8",
    )
    monkeypatch.setattr(
        formal_eval.evaluation_module,
        "PROTOCOL",
        PROTOCOL_V17,
    )

    context = load_run_context(tmp_path)

    assert context.delta_t == 0.5
    assert context.policy_interval_s == 0.5
    assert context.total_steps == 2000


def test_v15_a2g_blind_runner_builds_three_matched_halfstep_jobs(tmp_path):
    jobs = runner.build_jobs(output_root=tmp_path)
    assert [job.level for job in jobs] == list(DATA_LEVELS)
    assert all(job.episodes == 3000 for job in jobs)
    for job in jobs:
        assert job.order == FROZEN_PRIGA_ORDERS[job.level]
        command = list(job.command)
        assert command[command.index("--episodes") + 1] == "3000"
        assert command[command.index("--total_steps") + 1] == "2000"
        assert "--a2g_blind" in command
        assert "--save_eval_checkpoints" in command
        assert command[command.index("--variant") + 1] == "paper_lookahead"
        assert command[command.index("--map_neighborhood_steps") + 1] == "5"
        assert command[command.index("--a2g_potential_weight") + 1] == "0"
        assert command[command.index("--a2g_upload_margin_weight") + 1] == "0"
        assert command[command.index("--upload_rate_weight") + 1] == "0"
        assert command[command.index("--upload_delay_weight") + 1] == "10"

    manifest = runner.build_manifest(jobs, device="cpu")
    assert manifest["episodes"] == 3000
    assert manifest["levels"] == list(DATA_LEVELS)
    assert manifest["blind_profile"]["a2g_blind"] is True
    assert manifest["training_protocol_version"] == PROTOCOL_V17.version
    assert manifest["training_protocol"]["delta_t_s"] == 0.5
    assert manifest["training_protocol"]["horizon_steps"] == 2000
    assert manifest["training_protocol"]["mission_horizon_s"] == 1000.0
    assert manifest["evaluation_protocol_version"] == PROTOCOL_V15.version
    assert manifest["evaluation_protocol"]["delta_t_s"] == 0.1
    assert manifest["evaluation_protocol"]["horizon_steps"] == 10000
    assert len(manifest["jobs"]) == 3


def test_v17_changes_only_slot_duration_and_training_horizon():
    assert PROTOCOL_V17.delta_t_s == 0.5
    assert PROTOCOL_V17.horizon_steps == 2000
    assert PROTOCOL_V17.mission_horizon_s == 1000.0
    for key in (
        "payload_low_mb",
        "payload_medium_mb",
        "payload_high_mb",
        "inspection_xy_m",
        "start_xy_m",
        "end_xy_m",
        "acceptance_radius_m",
        "arrival_mode",
        "outage_budget_s",
        "training_seed",
        "training_episodes",
        "gamma",
    ):
        assert getattr(PROTOCOL_V17, key) == getattr(PROTOCOL_V15, key)


def test_formal_evaluator_uses_original_v15_protocol_for_all_candidates():
    source = {
        "protocol_version": PROTOCOL_V17.version,
        "protocol": PROTOCOL_V17.as_dict(),
        "protocol_mode": "final",
        "total_steps": 2000,
        "delta_t_s": 0.5,
        "dist_max": 0.1,
        "a2g_blind": True,
        "a2g_potential_weight": 0.0,
        "a2g_upload_margin_weight": 0.0,
        "upload_rate_weight": 0.0,
        "upload_delay_weight": 10.0,
    }
    source_before = dict(source)
    formal = formal_eval.formal_eval_config(source)
    assert source == source_before
    assert formal["protocol_version"] == PROTOCOL_V15.version
    assert formal["protocol"] == PROTOCOL_V15.as_dict()
    assert formal["total_steps"] == 10000
    assert formal["delta_t_s"] == 0.1
    assert formal["dist_max"] == PROTOCOL_V15.world_speed_max
    assert formal["a2g_blind"] is True
    assert formal_eval.candidate_episodes() == tuple(
        range(25, 3001, 25)
    )
    assert len(formal_eval.candidate_episodes()) == 120


def test_formal_candidate_cache_rejects_another_evaluation_protocol(
    tmp_path,
):
    cache = tmp_path / "metrics.json"
    cache.write_text(
        json.dumps(
            {
                "episode": 25,
                "checkpoint_sha256": "abc",
                "evaluation_protocol_version": "stale-protocol",
            }
        ),
        encoding="utf-8",
    )

    assert (
        formal_eval._read_cached_candidate(
            cache,
            episode=25,
            checkpoint_sha256="abc",
        )
        is None
    )
