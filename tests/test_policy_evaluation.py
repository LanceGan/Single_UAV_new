import json
import hashlib
import math
import os
from pathlib import Path
import subprocess
import sys

import pytest

import numpy as np

from simulation_protocol import PROTOCOL


def test_load_run_context_rejects_removed_ddpg_configuration(tmp_path):
    from evaluate_policy import STATE_SCHEMA, load_run_context

    data_dir = Path(__file__).resolve().parents[1] / "results" / "datas"
    map_hashes = {
        name: hashlib.sha256((data_dir / name).read_bytes()).hexdigest()
        for name in ("Radio_datas.npz", "Radio_datas_A2G.npz")
    }
    config = {
        "algorithm": "ddpg",
        "data_level": "low",
        "episodes": 1000,
        "map_hashes": map_hashes,
        "net_width": 256,
        "order": [1, 6, 2, 3, 5, 4],
        "outage_max_s": 100.0,
        "payloads_mb": [90.0, 90.0, 60.0, 60.0, 90.0, 60.0],
        "state_dim": 8,
        "qos_constraint": "max_contiguous_outage",
        "outage_probability_threshold": 0.3,
        "uav_h": 1.0,
        "state_schema": STATE_SCHEMA,
        "variant": "baseline",
    }
    (tmp_path / "run_config.json").write_text(json.dumps(config), encoding="utf-8")

    with pytest.raises(ValueError, match="unsupported algorithm"):
        load_run_context(tmp_path)


def test_load_run_context_reads_v5_horizon_and_qos_mode(tmp_path):
    from evaluate_policy import STATE_SCHEMA, _build_world, load_run_context

    data_dir = Path(__file__).resolve().parents[1] / "results" / "datas"
    map_hashes = {
        name: hashlib.sha256((data_dir / name).read_bytes()).hexdigest()
        for name in ("Radio_datas.npz", "Radio_datas_A2G.npz")
    }
    config = {
        "algorithm": "td3_bc",
        "data_level": "low",
        "episodes": 3000,
        "map_hashes": map_hashes,
        "net_width": 256,
        "order": [1, 6, 2, 3, 5, 4],
        "outage_max_s": 6.0,
        "payloads_mb": [90.0, 90.0, 60.0, 60.0, 90.0, 60.0],
        "state_dim": 8,
        "qos_constraint": "max_contiguous_outage",
        "uav_h": 1.0,
        "state_schema": STATE_SCHEMA,
        "variant": "A",
        "total_steps": 2000,
        "qos_enforcement": "continue",
    }
    (tmp_path / "run_config.json").write_text(json.dumps(config), encoding="utf-8")

    context = load_run_context(tmp_path)
    assert context.total_steps == 2000
    assert context.qos_enforcement == "continue"
    assert _build_world(context).T == 2000
    assert _build_world(context).qos_enforcement == "continue"


def _final_config():
    from evaluate_policy import STATE_SCHEMA, _map_hashes

    return {
        "algorithm": "td3_bc",
        "data_level": "low",
        "episodes": PROTOCOL.training_episodes,
        "map_hashes": _map_hashes("final"),
        "net_width": 256,
        "order": list(range(1, 9)),
        "outage_max_s": PROTOCOL.outage_budget_s,
        "payloads_mb": PROTOCOL.payloads("low").tolist(),
        "state_dim": 8,
        "qos_constraint": "max_contiguous_outage",
        "uav_h": PROTOCOL.uav_altitude_m / 100.0,
        "state_schema": STATE_SCHEMA,
        "variant": "baseline",
        "total_steps": PROTOCOL.horizon_steps,
        "qos_enforcement": "continue",
        "outage_probability_threshold": PROTOCOL.outage_probability_threshold,
        "protocol_mode": "final",
        "protocol_version": PROTOCOL.version,
        "protocol": PROTOCOL.as_dict(),
        "delta_t_s": PROTOCOL.delta_t_s,
        "dist_max": PROTOCOL.world_speed_max,
        "bandwidth_mhz": PROTOCOL.bandwidth_mhz,
    }


def test_final_context_accepts_exact_protocol(tmp_path):
    from evaluate_policy import _build_world, load_run_context

    config = _final_config()
    config["acceptance_radius_m"] = 10.0
    config["arrival_mode"] = "endpoint"
    config["heading_representation"] = "target_bearing_residual"
    config["heading_residual_limit_deg"] = 45.0
    (tmp_path / "run_config.json").write_text(json.dumps(config), encoding="utf-8")

    context = load_run_context(tmp_path)
    assert context.protocol_mode == "final"
    assert context.dist_max == pytest.approx(PROTOCOL.world_speed_max)
    assert context.acceptance_radius_m == pytest.approx(10.0)
    assert context.arrival_mode == "endpoint"
    assert context.heading_representation == "target_bearing_residual"
    assert math.degrees(context.heading_residual_limit_rad) == pytest.approx(
        45.0
    )
    world = _build_world(context)
    assert world.acceptance_radius_m == pytest.approx(10.0)
    assert world.arrival_mode == "endpoint"


def test_final_dual_lookahead_context_uses_five_steps(tmp_path):
    from evaluate_policy import (
        DUAL_LOOKAHEAD_STATE_SCHEMA,
        _build_world,
        load_run_context,
    )

    config = _final_config()
    config.update(
        {
            "state_dim": 14,
            "variant": "AB",
            "map_neighborhood_steps": 5,
            "state_schema": DUAL_LOOKAHEAD_STATE_SCHEMA,
            "acceptance_radius_m": 10.0,
            "arrival_mode": "endpoint",
            "heading_representation": "absolute",
            "heading_residual_limit_deg": None,
            "a2g_blind": False,
        }
    )
    (tmp_path / "run_config.json").write_text(
        json.dumps(config),
        encoding="utf-8",
    )

    context = load_run_context(tmp_path)
    world = _build_world(context)

    assert context.map_neighborhood_steps == 5
    assert world.map_neighborhood_steps == 5
    assert world.state_dim == 14


def _paper_lookahead_config():
    from evaluate_policy import PAPER_LOOKAHEAD_STATE_SCHEMA

    config = _final_config()
    config.update(
        {
            "state_dim": 12,
            "variant": "paper_lookahead",
            "map_neighborhood_steps": 5,
            "state_schema": PAPER_LOOKAHEAD_STATE_SCHEMA,
            "a2g_blind": False,
        }
    )
    return config


def test_legacy_paper_lookahead_config_defaults_to_eight_by_five(tmp_path):
    from evaluate_policy import _build_world, load_run_context

    config = _paper_lookahead_config()
    assert "lookahead_enabled" not in config
    assert "lookahead_directions" not in config
    assert "lookahead_samples" not in config
    (tmp_path / "run_config.json").write_text(
        json.dumps(config),
        encoding="utf-8",
    )

    context = load_run_context(tmp_path)
    world = _build_world(context)

    assert context.lookahead_enabled is True
    assert context.lookahead_directions == 8
    assert context.lookahead_samples == 5
    assert context.map_neighborhood_steps == 5
    assert world.lookahead_enabled is True
    assert world.lookahead_directions == 8
    assert world.lookahead_samples == 5
    assert world.state_dim == 12


def test_configurable_paper_lookahead_context_round_trips(tmp_path):
    from evaluate_policy import (
        PAPER_LOOKAHEAD_CONFIGURABLE_STATE_SCHEMA,
        _build_world,
        load_run_context,
    )

    config = _paper_lookahead_config()
    config.update(
        {
            "map_neighborhood_steps": 3,
            "lookahead_enabled": True,
            "lookahead_directions": 4,
            "lookahead_samples": 3,
            "state_schema": PAPER_LOOKAHEAD_CONFIGURABLE_STATE_SCHEMA,
        }
    )
    (tmp_path / "run_config.json").write_text(
        json.dumps(config),
        encoding="utf-8",
    )

    context = load_run_context(tmp_path)
    world = _build_world(context)

    assert context.lookahead_enabled is True
    assert context.lookahead_directions == 4
    assert context.lookahead_samples == 3
    assert context.map_neighborhood_steps == 3
    assert world.lookahead_directions == 4
    assert world.lookahead_samples == 3
    assert world.state_dim == 12


def test_disabled_paper_lookahead_context_keeps_12d_placeholder(tmp_path):
    from evaluate_policy import (
        PAPER_LOOKAHEAD_DISABLED_STATE_SCHEMA,
        _build_world,
        load_run_context,
    )

    config = _paper_lookahead_config()
    config.update(
        {
            "lookahead_enabled": False,
            "lookahead_directions": None,
            "lookahead_samples": None,
            "state_schema": PAPER_LOOKAHEAD_DISABLED_STATE_SCHEMA,
        }
    )
    (tmp_path / "run_config.json").write_text(
        json.dumps(config),
        encoding="utf-8",
    )

    context = load_run_context(tmp_path)
    world = _build_world(context)
    state, _ = world.reset()

    assert context.lookahead_enabled is False
    assert context.lookahead_directions is None
    assert context.lookahead_samples is None
    assert world.lookahead_enabled is False
    assert world.state_dim == 12
    np.testing.assert_array_equal(state[8:12], np.zeros(4))


def test_disabled_paper_lookahead_rejects_active_j_l_fields(tmp_path):
    from evaluate_policy import (
        PAPER_LOOKAHEAD_DISABLED_STATE_SCHEMA,
        load_run_context,
    )

    config = _paper_lookahead_config()
    config.update(
        {
            "lookahead_enabled": False,
            "lookahead_directions": 8,
            "lookahead_samples": 5,
            "state_schema": PAPER_LOOKAHEAD_DISABLED_STATE_SCHEMA,
        }
    )
    (tmp_path / "run_config.json").write_text(
        json.dumps(config),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="disabled paper_lookahead"):
        load_run_context(tmp_path)


def test_configured_paper_lookahead_rejects_legacy_schema_label(tmp_path):
    from evaluate_policy import PAPER_LOOKAHEAD_STATE_SCHEMA, load_run_context

    config = _paper_lookahead_config()
    config.update(
        {
            "map_neighborhood_steps": 3,
            "lookahead_enabled": True,
            "lookahead_directions": 4,
            "lookahead_samples": 3,
            "state_schema": PAPER_LOOKAHEAD_STATE_SCHEMA,
        }
    )
    (tmp_path / "run_config.json").write_text(
        json.dumps(config),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="state schema"):
        load_run_context(tmp_path)


def test_final_context_without_arrival_fields_replays_frozen_segment_protocol(tmp_path):
    from evaluate_policy import load_run_context

    (tmp_path / "run_config.json").write_text(
        json.dumps(_final_config()), encoding="utf-8"
    )

    context = load_run_context(tmp_path)

    assert context.acceptance_radius_m == pytest.approx(
        PROTOCOL.acceptance_radius_m
    )
    assert context.arrival_mode == "segment"


def test_final_context_rejects_wrong_step_distance(tmp_path):
    from evaluate_policy import load_run_context

    config = _final_config()
    config["dist_max"] = 0.002
    (tmp_path / "run_config.json").write_text(
        json.dumps(config), encoding="utf-8"
    )

    with pytest.raises(ValueError, match="dist_max"):
        load_run_context(tmp_path)


def test_final_context_allows_scanned_budget_only_with_explicit_override(tmp_path):
    from evaluate_policy import load_run_context

    config = _final_config()
    config["outage_max_s"] = 3.0
    (tmp_path / "run_config.json").write_text(
        json.dumps(config), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="explicit override"):
        load_run_context(tmp_path)

    config["allow_qos_budget_override"] = True
    (tmp_path / "run_config.json").write_text(
        json.dumps(config), encoding="utf-8"
    )
    context = load_run_context(tmp_path)
    assert context.outage_max_s == pytest.approx(3.0)


def test_final_trajectory_plot_uses_eight_point_v6_maps(tmp_path):
    from evaluate_policy import load_run_context, plot_trajectory

    (tmp_path / "run_config.json").write_text(
        json.dumps(_final_config()), encoding="utf-8"
    )
    context = load_run_context(tmp_path)
    positions_m = np.asarray(
        [PROTOCOL.start_xy_m, PROTOCOL.inspection_xy_m[0], PROTOCOL.end_xy_m],
        dtype=float,
    )
    trace = {"positions": positions_m / 100.0}
    output = tmp_path / "trajectory"

    plot_trajectory(context, trace, output, "final")

    assert output.with_suffix(".pdf").is_file()
    assert output.with_suffix(".png").is_file()


def test_load_run_context_scales_time_slots_without_changing_horizon(tmp_path):
    from evaluate_policy import STATE_SCHEMA, _build_world, load_run_context

    data_dir = Path(__file__).resolve().parents[1] / "results" / "datas"
    map_hashes = {
        name: hashlib.sha256((data_dir / name).read_bytes()).hexdigest()
        for name in ("Radio_datas.npz", "Radio_datas_A2G.npz")
    }
    config = {
        "algorithm": "td3_bc",
        "data_level": "low",
        "episodes": 3000,
        "map_hashes": map_hashes,
        "net_width": 256,
        "order": [1, 6, 2, 3, 5, 4],
        "outage_max_s": 6.0,
        "payloads_mb": [90.0, 90.0, 60.0, 60.0, 90.0, 60.0],
        "state_dim": 8,
        "qos_constraint": "max_contiguous_outage",
        "uav_h": 1.0,
        "state_schema": STATE_SCHEMA,
        "variant": "A",
        "total_steps": 2000,
        "qos_enforcement": "continue",
    }
    (tmp_path / "run_config.json").write_text(json.dumps(config), encoding="utf-8")

    context = load_run_context(
        tmp_path,
        delta_t=0.1,
        policy_interval_s=0.5,
        bandwidth_mhz=20.0,
    )
    world = _build_world(context)

    assert context.total_steps == 10000
    assert context.action_repeat == 5
    assert context.dist_max == pytest.approx(0.05)
    assert world.T * world.delta_T == pytest.approx(1000.0)
    assert world.BandWidth == pytest.approx(20.0)


@pytest.mark.parametrize("total_steps", [0, -1])
def test_load_run_context_rejects_invalid_total_steps(tmp_path, total_steps):
    from evaluate_policy import STATE_SCHEMA, load_run_context

    data_dir = Path(__file__).resolve().parents[1] / "results" / "datas"
    map_hashes = {
        name: hashlib.sha256((data_dir / name).read_bytes()).hexdigest()
        for name in ("Radio_datas.npz", "Radio_datas_A2G.npz")
    }
    config = {
        "algorithm": "td3_bc",
        "data_level": "low",
        "episodes": 3000,
        "map_hashes": map_hashes,
        "net_width": 256,
        "order": [1, 6, 2, 3, 5, 4],
        "outage_max_s": 6.0,
        "payloads_mb": [90.0, 90.0, 60.0, 60.0, 90.0, 60.0],
        "state_dim": 8,
        "qos_constraint": "max_contiguous_outage",
        "uav_h": 1.0,
        "state_schema": STATE_SCHEMA,
        "variant": "A",
        "total_steps": total_steps,
    }
    (tmp_path / "run_config.json").write_text(json.dumps(config), encoding="utf-8")

    with pytest.raises(ValueError, match="total_steps"):
        load_run_context(tmp_path)


def test_load_run_context_rejects_unknown_qos_mode(tmp_path):
    from evaluate_policy import STATE_SCHEMA, load_run_context

    data_dir = Path(__file__).resolve().parents[1] / "results" / "datas"
    map_hashes = {
        name: hashlib.sha256((data_dir / name).read_bytes()).hexdigest()
        for name in ("Radio_datas.npz", "Radio_datas_A2G.npz")
    }
    config = {
        "algorithm": "td3_bc",
        "data_level": "low",
        "episodes": 3000,
        "map_hashes": map_hashes,
        "net_width": 256,
        "order": [1, 6, 2, 3, 5, 4],
        "outage_max_s": 6.0,
        "payloads_mb": [90.0, 90.0, 60.0, 60.0, 90.0, 60.0],
        "state_dim": 8,
        "qos_constraint": "max_contiguous_outage",
        "uav_h": 1.0,
        "state_schema": STATE_SCHEMA,
        "variant": "A",
        "qos_enforcement": "unknown",
    }
    (tmp_path / "run_config.json").write_text(json.dumps(config), encoding="utf-8")

    with pytest.raises(ValueError, match="qos_enforcement"):
        load_run_context(tmp_path)


def test_checkpoint_paths_reject_removed_ddpg_algorithm(tmp_path):
    from evaluate_policy import checkpoint_paths

    with pytest.raises(ValueError, match="unsupported algorithm"):
        checkpoint_paths(tmp_path, "ddpg", 1000)


@pytest.mark.parametrize(
    "best_episode,expected",
    [(45, True), (885, False), (None, None)],
)
def test_training_provenance_flags_guidance_eligible_best_episode(best_episode, expected):
    from evaluate_policy import training_provenance

    provenance = training_provenance(
        {"exploration_strategy": "guided", "guided_warmup_episodes": 200},
        best_episode,
    )

    assert provenance["exploration_strategy"] == "guided"
    assert provenance["guided_warmup_episodes"] == 200
    assert provenance["training_best_in_guided_period"] is expected


def test_training_provenance_handles_persistent_mapguide_floor():
    from evaluate_policy import training_provenance

    provenance = training_provenance(
        {
            "exploration_strategy": "guided",
            "guided_warmup_episodes": 400,
            "guide_prob": 0.5,
            "guide_min_prob": 0.5,
        },
        2000,
    )

    assert provenance["training_best_in_guided_period"] is True


def test_evaluator_import_does_not_initialize_cuda():
    environment = os.environ.copy()
    environment["CUDA_VISIBLE_DEVICES"] = "-1"

    result = subprocess.run(
        [sys.executable, "-c", "import evaluate_policy; print('cpu-safe')"],
        cwd=Path(__file__).resolve().parents[1],
        env=environment,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "cpu-safe"


@pytest.mark.parametrize(
    "overrides,expected",
    [
        ({"terminal": True}, (True, "success")),
        ({"max_contiguous_outage_s": 100.5}, (False, "qos_violation")),
        ({"step": 1000}, (False, "timeout")),
        ({"uploaded_mb": 449.0}, (False, "incomplete_upload_at_target")),
    ],
)
def test_classify_termination_prioritizes_mission_constraints(overrides, expected):
    from evaluate_policy import classify_termination

    values = {
        "terminal": False,
        "step": 500,
        "max_steps": 1000,
        "max_contiguous_outage_s": 10.0,
        "outage_max_s": 100.0,
        "visited_points": 6,
        "expected_points": 6,
        "uploaded_mb": 450.0,
        "expected_upload_mb": 450.0,
    }
    values.update(overrides)

    assert classify_termination(**values) == expected


def test_load_run_context_requires_a_complete_td3_configuration(tmp_path):
    from evaluate_policy import load_run_context

    with pytest.raises(FileNotFoundError, match="run_config.json"):
        load_run_context(tmp_path)

    (tmp_path / "run_config.json").write_text(
        json.dumps({"algorithm": "td3", "state_dim": 8}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="missing required fields"):
        load_run_context(tmp_path)


def test_load_actor_rejects_checkpoint_with_wrong_state_dimension(tmp_path):
    import numpy as np
    import torch

    from evaluate_policy import load_actor
    from td3_actor import Actor

    wrong_actor = Actor(7, 2, 256, torch.tensor([np.pi, 0.25]))
    checkpoint = Path(tmp_path) / "wrong.pth"
    torch.save(wrong_actor.state_dict(), checkpoint)

    with pytest.raises(ValueError, match="incompatible"):
        load_actor(checkpoint, state_dim=8, net_width=256)



def _report(
    success,
    visited=6,
    uploaded=450.0,
    time_s=150.0,
    delay_s=100.0,
    mission_complete=None,
    qos_feasible=None,
    outage_s=None,
    outage_limit_s=5.0,
):
    complete = success if mission_complete is None else mission_complete
    qos = success if qos_feasible is None else qos_feasible
    return {
        "success": success,
        "qos_feasible": qos,
        "mission_complete": complete,
        "visited_inspection_points": visited,
        "uploaded_mb": uploaded,
        "task_time_s": time_s,
        "transmission_delay_s": delay_s,
        "outage_time_s": outage_s,
        "outage_limit_s": outage_limit_s,
    }


def test_selection_key_prefers_feasible_then_lower_objective_then_progress():
    from evaluate_policy import selection_key

    ranked = sorted(
        [
            _report(False, visited=2, uploaded=150.0),
            _report(True, time_s=160.0, delay_s=100.0),
            _report(False, visited=5, uploaded=380.0),
            _report(True, time_s=140.0, delay_s=100.0),
        ],
        key=selection_key,
    )

    assert [(r["success"], r["task_time_s"], r["visited_inspection_points"]) for r in ranked] == [
        (True, 140.0, 6), (True, 160.0, 6), (False, 150.0, 5), (False, 150.0, 2)]


def test_selection_key_ranks_complete_infeasible_before_incomplete():
    from evaluate_policy import selection_key

    ranked = sorted(
        [
            _report(False, visited=5, uploaded=400.0, time_s=90.0),
            _report(
                False,
                mission_complete=True,
                visited=6,
                uploaded=450.0,
                time_s=220.0,
                delay_s=140.0,
            ),
            _report(
                False,
                mission_complete=True,
                visited=6,
                uploaded=450.0,
                time_s=210.0,
                delay_s=130.0,
            ),
        ],
        key=selection_key,
    )

    assert [record["mission_complete"] for record in ranked] == [True, True, False]
    assert [record["task_time_s"] for record in ranked[:2]] == [210.0, 220.0]


def test_selection_can_choose_best_infeasible_checkpoint():
    from evaluate_policy import selection_key

    worse = _report(
        False,
        mission_complete=True,
        qos_feasible=False,
        outage_s=9.0,
    )
    better = _report(
        False,
        mission_complete=True,
        qos_feasible=False,
        outage_s=6.0,
    )
    assert selection_key(better) < selection_key(worse)


def test_checkpoint_paths_include_eval_best_only_when_saved(tmp_path):
    from evaluate_policy import checkpoint_paths

    assert "eval_best" not in checkpoint_paths(tmp_path, "td3", 1000)
    (tmp_path / "models").mkdir()
    (tmp_path / "models" / "td3_td3_actoreval_best.pth").write_bytes(b"")
    assert checkpoint_paths(tmp_path, "td3", 1000)["eval_best"].name == "td3_td3_actoreval_best.pth"


def test_checkpoint_paths_for_demonstration_variants_use_base_agent_file_names(tmp_path):
    from evaluate_policy import checkpoint_paths

    paths = checkpoint_paths(tmp_path, "td3_bc", 1000)
    assert paths["final"].name == "td3_bc_td3_actor1000.pth"


def test_checkpoint_paths_and_display_name_support_ppo(tmp_path):
    from evaluate_policy import checkpoint_paths, method_display_name

    paths = checkpoint_paths(tmp_path, "ppo", 3000)
    assert paths["final"].name == "ppo_ppo_actor3000.pth"
    assert method_display_name("ppo") == "PPO"


def test_standard_agent_best_episode_is_never_marked_guided():
    from evaluate_policy import training_provenance

    provenance = training_provenance(
        {"exploration_strategy": "guided", "guided_warmup_episodes": 400, "guide_prob": 0.0}, 45)
    assert provenance["training_best_in_guided_period"] is False
