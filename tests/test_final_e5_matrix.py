from pathlib import Path
import json

import numpy as np

import run_final_e5 as matrix
from run_final_mco import FinalGridGraph
import final_sequences
from final_launch_profiles import PROFILE_VERSION
from simulation_protocol import PROTOCOL


def test_final_e5_has_final_six_pipelines():
    assert len(matrix.PIPELINES) == 6
    ids = {pipeline.pipeline_id for pipeline in matrix.PIPELINES}
    assert ids == {
        "drm_ho",
        "distance_tsp_ca_td3",
        "mco_astar_eeap_pso",
        "eega_td3",
        "capud_g2a_tsp_ppo",
        "sa_d3qn",
    }
    assert not any("transformer" in value.lower() for value in ids)
    assert "weighted_tsp_td3" not in ids
    assert "drl_sa" not in ids
    capud = next(
        pipeline
        for pipeline in matrix.PIPELINES
        if pipeline.pipeline_id == "capud_g2a_tsp_ppo"
    )
    assert capud.order_method == "g2a_tsp"
    assert capud.a2g_blind is True


def test_default_e5_selection_contains_all_six_self_contained_pipelines():
    selected = {pipeline.pipeline_id for pipeline in matrix.select_pipelines()}
    assert selected == {pipeline.pipeline_id for pipeline in matrix.PIPELINES}
    assert selected == {
        pipeline.pipeline_id
        for pipeline in matrix.select_pipelines(include_shared=True)
    }
    assert not matrix.SHARED_PIPELINE_IDS


def test_all_learning_e5_run_dirs_are_local_to_the_e5_output_root(tmp_path):
    for pipeline_id in (
        "drm_ho",
        "distance_tsp_ca_td3",
        "capud_g2a_tsp_ppo",
        "eega_td3",
        "sa_d3qn",
    ):
        pipeline = next(
            item for item in matrix.PIPELINES if item.pipeline_id == pipeline_id
        )
        output = matrix.run_dir(tmp_path, pipeline, "low")
        assert str(output).startswith(str(tmp_path))
        assert "E1" not in output.parts
        assert "E3" not in output.parts


def test_capud_e5_run_dir_uses_ppo_output_contract(tmp_path):
    pipeline = next(
        item for item in matrix.PIPELINES
        if item.pipeline_id == "capud_g2a_tsp_ppo"
    )
    assert matrix.run_dir(tmp_path, pipeline, "low") == (
        tmp_path
        / "capud_g2a_tsp_ppo"
        / "baseline"
        / "low"
        / "ppo"
    )


def test_explicit_e5_selection_can_select_one_self_contained_pipeline():
    selected = {
        pipeline.pipeline_id
        for pipeline in matrix.select_pipelines(("drm_ho",))
    }
    assert selected == {"drm_ho"}


def test_mco_e5_pipeline_uses_frozen_order_and_deterministic_runner(tmp_path):
    pipeline = next(
        item for item in matrix.PIPELINES
        if item.pipeline_id == "mco_astar_eeap_pso"
    )
    order = [1, 2, 3, 4, 5, 6, 7, 8]
    command = matrix.build_command(
        pipeline=pipeline,
        level="low",
        order=order,
        output=matrix.run_dir(tmp_path, pipeline, "low"),
        base=tmp_path / pipeline.pipeline_id,
        python="python3",
    )
    assert command[1].endswith("run_final_mco.py")
    assert "--level" in command
    assert command[command.index("--order") + 1] == "1,2,3,4,5,6,7,8"
    assert command[command.index("--output") + 1] == str(
        matrix.run_dir(tmp_path, pipeline, "low")
    )


def test_mco_final_grid_uses_10m_eight_neighbour_lattice():
    graph = FinalGridGraph(
        PROTOCOL.world_length,
        0.1,
        transition_spacing=PROTOCOL.world_speed_max,
    )
    assert graph.spacing == 0.1
    assert graph.transition_spacing == 0.02
    assert graph.nx == graph.ny == 201
    assert len(graph.positions) == 201 * 201
    center = 100 * graph.nx + 100
    assert len(graph.neighbors[center]) == 8
    diagonal = center + graph.nx + 1
    assert len(graph.transition_samples(center, diagonal)) == 8
    cardinal = center + 1
    assert len(graph.transition_samples(center, cardinal)) == 5


def test_mco_final_grid_connects_off_grid_inspection_points_exactly():
    point = (5.55, 11.45)
    graph = FinalGridGraph(
        PROTOCOL.world_length,
        0.1,
        transition_spacing=PROTOCOL.world_speed_max,
        special_points=(point,),
    )
    assert len(graph.positions) == 201 * 201 + 1
    special_node = len(graph.positions) - 1
    np.testing.assert_allclose(graph.positions[special_node], point)
    nearest_grid = graph.neighbors[special_node][0]
    assert special_node in graph.neighbors[nearest_grid]


def _learning_config(profile, pipeline, order, level="low"):
    nested_name = (
        "navigation_pretraining"
        if profile.algorithm == "ppo"
        else "target_bearing_pretraining"
    )
    config = {
        "protocol_mode": "final",
        "protocol_version": PROTOCOL.version,
        "protocol": PROTOCOL.as_dict(),
        "algorithm": profile.algorithm,
        "data_level": level,
        "episodes": PROTOCOL.training_episodes,
        "total_steps": PROTOCOL.horizon_steps,
        "seed": PROTOCOL.training_seed,
        "gamma": PROTOCOL.gamma,
        "objective_w1": 0.5,
        "objective_w2": 0.5,
        "preflight_success": True,
        "allow_preflight_failure": False,
        "preflight_allowed_failure": False,
        "device": "cpu",
        "variant": profile.variant,
        "map_neighborhood_steps": profile.map_neighborhood_steps,
        "qos_enforcement": "continue",
        "qos_constraint": "max_contiguous_outage",
        "order": list(order),
        "payloads_mb": PROTOCOL.payloads(level).tolist(),
        "map_hashes": matrix._protocol_map_hashes(),
        "dist_max": PROTOCOL.world_speed_max,
        "delta_t_s": PROTOCOL.delta_t_s,
        "a2g_blind": profile.a2g_blind,
        "state_dim": profile.state_dim,
        "heading_representation": profile.heading_representation,
        "heading_residual_limit_deg": profile.heading_residual_limit_deg,
        "target_bearing_pretrain_updates": (
            profile.target_bearing_pretrain_updates
        ),
        "target_bearing_pretrain_samples": profile.target_bearing_pretrain_samples,
        "target_bearing_anchor_weight": profile.target_bearing_anchor_weight,
        "random_heading_residual_init": profile.random_heading_residual_init,
        "acceptance_radius_m": profile.acceptance_radius_m,
        "arrival_mode": profile.arrival_mode,
        "navigation_speed_floor_mps": profile.navigation_speed_floor_mps,
        "navigation_goal_radius_m": profile.navigation_goal_radius_m,
        "safe_navigation_pretraining": profile.safe_navigation_pretraining,
        "actor_learning_rate": profile.actor_learning_rate,
        "critic_learning_rate": profile.critic_learning_rate,
        "actor_update_frequency": profile.actor_update_frequency,
        "rollback_on_regression": profile.rollback_on_regression,
        "learning_rate": profile.learning_rate,
        "navigation_heading_limit_deg": profile.navigation_heading_limit_deg,
        "progress_weight": profile.progress_weight,
        "outage_risk_weight": profile.outage_risk_weight,
        "contiguous_outage_weight": profile.contiguous_outage_weight,
        "a2g_potential_weight": profile.a2g_potential_weight,
        "a2g_upload_margin_weight": profile.a2g_upload_margin_weight,
        "a2g_upload_safety_margin_s": profile.a2g_upload_safety_margin_s,
        "a2g_upload_slowdown_speed_mps": (
            profile.a2g_upload_slowdown_speed_mps
        ),
        "upload_delay_weight": profile.upload_delay_weight,
        "upload_rate_weight": profile.upload_rate_weight,
        "upload_rate_reference_mb_s": profile.upload_rate_reference_mb_s,
        nested_name: {
            "updates": profile.target_bearing_pretrain_updates,
            "samples": profile.target_bearing_pretrain_samples,
        },
    }
    if profile.algorithm in ("td3", "td3_bc"):
        config.update(
            {
                "teacher": profile.teacher,
                "guide_prob": profile.guide_prob,
                "guide_min_prob": profile.guide_min_prob,
                "guided_warmup_episodes": profile.guided_warmup_episodes,
                "bc_weight": profile.bc_weight,
                "bc_min_weight": profile.bc_min_weight,
                "bc_decay_episodes": profile.bc_decay_episodes,
                "demo_fraction": profile.demo_fraction,
            }
        )
    elif profile.algorithm == "d3qn":
        config.update(
            {
                "teacher": "none",
                "pretrain_demo_episodes": 0,
                "pretrain_updates": 0,
                "n_step": profile.n_step,
                "action_repeat": profile.action_repeat,
                "epsilon_start": profile.epsilon_start,
                "epsilon_end": profile.epsilon_end,
                "epsilon_decay_steps": profile.epsilon_decay_steps,
                "target_bearing_outage_weight": (
                    profile.target_bearing_outage_weight
                ),
                "target_bearing_dagger_iterations": (
                    profile.target_bearing_dagger_iterations
                ),
                "mapguide_navigation_pretrain_trajectories": (
                    profile.mapguide_navigation_pretrain_trajectories
                ),
                "mapguide_navigation_pretrain_updates": (
                    profile.mapguide_navigation_pretrain_updates
                ),
            }
        )
    elif profile.algorithm == "ppo":
        config.update(
            {
                "method": "capud_ppo",
                "capud_inspired": True,
                "capud_adaptation": {"source": "Oh et al.; P3 adaptation"},
                "teacher": "none",
            }
        )
    return config


def _write_learning_run(
    run,
    pipeline,
    order=(1, 2, 3, 4, 5, 6, 7, 8),
    *,
    level="low",
):
    profile = matrix.pipeline_profile(pipeline)
    run.mkdir()
    config = _learning_config(profile, pipeline, order, level)
    (run / "run_config.json").write_text(json.dumps(config), encoding="utf-8")
    (run / "eval_history.json").write_text(
        json.dumps(
            {
                "eval_best": {
                    "episode": 25,
                    "mission_complete": False,
                    "qos_feasible": False,
                    "visited_inspection_points": 4,
                    "uploaded_mb": 220.0,
                },
                "history": [{"episode": 25}],
            }
        ),
        encoding="utf-8",
    )
    np.savez(
        run / "training_history.npz",
        episode_rewards=np.zeros(PROTOCOL.training_episodes),
        episode_guided=np.zeros(PROTOCOL.training_episodes, dtype=bool),
    )
    return config


def test_drm_ho_matrix_command_records_frozen_parameters(tmp_path):
    pipeline = next(item for item in matrix.PIPELINES if item.pipeline_id == "drm_ho")
    command = matrix.build_command(
        pipeline=pipeline,
        level="low",
        order=[1, 2, 3, 4, 5, 6, 7, 8],
        output=matrix.run_dir(tmp_path, pipeline, "low"),
        base=tmp_path / pipeline.pipeline_id,
        python="python3",
    )
    text = " ".join(command)
    assert "--protocol_mode final" in text
    assert "--total_steps 10000" in text
    assert "--outage_max_s 5.0" in text
    assert "--episodes 1000" in text
    assert "--teacher none" in text
    assert "--guide_min_prob 0" in text
    assert "--bc_weight 0" in text
    assert "--order 1,2,3,4,5,6,7,8" in text
    assert "--heading_representation target_bearing_residual" in text
    assert "--heading_residual_limit_deg 30" in text
    assert "--target_bearing_pretrain_updates 0" in text
    assert "--target_bearing_pretrain_samples 0" in text
    assert "--target_bearing_anchor_weight 0" in text
    assert "--variant baseline" in text
    assert "--map_neighborhood_steps 1" in text
    assert "--progress_weight 4" in text
    assert "--outage_risk_weight 40" in text
    assert "--contiguous_outage_weight 200" in text
    assert "--a2g_potential_weight 20" in text
    assert "--upload_delay_weight 10" in text
    assert "--upload_rate_weight 10" in text
    assert "--acceptance_radius_m 10" in text
    assert "--arrival_mode endpoint" in text


def test_e5_command_and_completion_support_cuda_device(tmp_path):
    pipeline = next(item for item in matrix.PIPELINES if item.pipeline_id == "drm_ho")
    command = matrix.build_command(
        pipeline=pipeline,
        level="low",
        order=[1, 2, 3, 4, 5, 6, 7, 8],
        output=matrix.run_dir(tmp_path, pipeline, "low"),
        base=tmp_path / pipeline.pipeline_id,
        python="python3",
        device="cuda",
    )
    assert command[command.index("--device") + 1] == "cuda"


def _learning_command(pipeline_id, tmp_path):
    pipeline = next(
        item for item in matrix.PIPELINES if item.pipeline_id == pipeline_id
    )
    return pipeline, matrix.build_command(
        pipeline=pipeline,
        level="low",
        order=[1, 2, 3, 4, 5, 6, 7, 8],
        output=matrix.run_dir(tmp_path, pipeline, "low"),
        base=tmp_path / pipeline.pipeline_id,
        python="python3",
    )


def test_eega_td3_is_g2a_only_and_uses_no_teacher_pretraining(tmp_path):
    _, command = _learning_command("eega_td3", tmp_path)
    assert "--algorithm" in command
    assert command[command.index("--algorithm") + 1] == "td3"
    assert "--a2g_blind" in command
    assert command[command.index("--guide_prob") + 1] == "0"
    assert command[command.index("--guide_min_prob") + 1] == "0"
    assert command[command.index("--bc_weight") + 1] == "0"
    assert command[command.index("--heading_representation") + 1] == (
        "target_bearing_residual"
    )
    assert command[command.index("--heading_residual_limit_deg") + 1] == "30"
    assert command[command.index("--target_bearing_pretrain_updates") + 1] == "0"
    assert command[command.index("--target_bearing_anchor_weight") + 1] == "0"
    assert command[command.index("--navigation_speed_floor_mps") + 1] == "5"
    assert "--random_heading_residual_init" in command
    assert "--safe_navigation_pretraining" not in command
    assert "--rollback_on_regression" not in command


def test_capud_ppo_uses_seven_dimensional_navigation_pretraining(tmp_path):
    _, command = _learning_command("capud_g2a_tsp_ppo", tmp_path)
    assert command[1].endswith("Train_CAPUD.py")
    assert command[command.index("--heading_representation") + 1] == (
        "target_bearing_residual"
    )
    assert command[command.index("--heading_residual_limit_deg") + 1] == "30"
    assert command[command.index("--navigation_speed_floor_mps") + 1] == "5"
    assert "--random_heading_residual_init" in command
    assert command[command.index("--target_bearing_pretrain_updates") + 1] == "0"
    assert command[command.index("--target_bearing_anchor_weight") + 1] == "0"
    assert "--a2g_blind" not in command


def test_sa_d3qn_uses_standard_epsilon_and_no_mapguide_pretraining(tmp_path):
    _, command = _learning_command("sa_d3qn", tmp_path)
    assert "--a2g_blind" in command
    assert command[command.index("--teacher") + 1] == "none"
    assert command[command.index("--pretrain_demo_episodes") + 1] == "0"
    assert command[command.index("--pretrain_updates") + 1] == "0"
    assert command[command.index("--target_bearing_pretrain_updates") + 1] == "0"
    assert command[command.index("--target_bearing_anchor_weight") + 1] == "0"
    assert command[command.index("--learning_rate") + 1] == "0.0001"
    assert command[command.index("--navigation_heading_limit_deg") + 1] == "30"
    assert command[command.index("--mapguide_navigation_pretrain_trajectories") + 1] == "0"
    assert command[command.index("--mapguide_navigation_pretrain_updates") + 1] == "0"
    assert "--rollback_on_regression" not in command
    assert command[command.index("--epsilon_start") + 1] == "1"
    assert command[command.index("--epsilon_end") + 1] == "0.05"
    assert command[command.index("--epsilon_decay_steps") + 1] == "300000"


def test_jobs_manifest_records_profile_and_never_skips_learning_commands(tmp_path):
    orders = {
        pipeline.pipeline_id: {
            "low": {
                "order": [1, 2, 3, 4, 5, 6, 7, 8]
            }
        }
        for pipeline in matrix.PIPELINES
    }
    jobs = matrix.jobs_for(
        tmp_path,
        orders,
        "python3",
        levels=("low",),
    )
    assert len(jobs) == 6
    assert all(job["command"] for job in jobs)
    for job in jobs:
        if job["launch_profile"] is None:
            continue
        assert job["launch_profile_version"] == PROFILE_VERSION
        assert job["launch_profile"]["version"] == PROFILE_VERSION


def test_final_yang_order_uses_final_20_mps_speed():
    expected = {
        "low": [1, 2, 7, 3, 4, 5, 6, 8],
        "medium": [1, 2, 7, 3, 4, 5, 6, 8],
        "high": [1, 2, 7, 3, 5, 4, 6, 8],
    }
    for level, order in expected.items():
        actual, meta = final_sequences.yang_final(level, seed=PROTOCOL.training_seed)
        assert actual == order
        assert meta["speed_mps"] == PROTOCOL.speed_max_mps


def test_final_g2a_sa_meta_uses_final_20_mps_speed():
    _, meta = final_sequences.sa_g2a_final("low", seed=PROTOCOL.training_seed)
    assert meta["speed_mps"] == PROTOCOL.speed_max_mps


def test_orders_cache_requires_matching_source_fingerprint(tmp_path, monkeypatch):
    cached = {
        "protocol_version": PROTOCOL.version,
        "cache_schema": matrix.ORDER_CACHE_SCHEMA,
        "source_fingerprint": "old",
        "orders": {"stale": {}},
    }
    (tmp_path / "orders.json").write_text(json.dumps(cached), encoding="utf-8")
    pipeline = matrix.PIPELINES[0]
    monkeypatch.setattr(matrix, "PIPELINES", (pipeline,))
    monkeypatch.setattr(matrix, "order_source_fingerprint", lambda: "current")

    def fake_solver(level, seed):
        return [1, 2, 3, 4, 5, 6, 7, 8], {"seed": seed}

    monkeypatch.setattr(matrix, "_final_sequence_solver", lambda method: fake_solver)
    orders = matrix.solve_orders(tmp_path, levels=("low",))

    payload = json.loads((tmp_path / "orders.json").read_text(encoding="utf-8"))
    assert payload["source_fingerprint"] == "current"
    assert payload["launch_profile_version"] == PROFILE_VERSION
    assert payload["cache_schema"] == matrix.ORDER_CACHE_SCHEMA
    assert orders[pipeline.pipeline_id]["low"]["order"] == [1, 2, 3, 4, 5, 6, 7, 8]


def test_orders_cache_merges_levels_without_discarding_frozen_orders(
    tmp_path, monkeypatch
):
    pipeline = matrix.PIPELINES[0]
    monkeypatch.setattr(matrix, "PIPELINES", (pipeline,))
    monkeypatch.setattr(matrix, "order_source_fingerprint", lambda: "current")

    calls = []

    def fake_solver(level, seed):
        calls.append(level)
        return [1, 2, 3, 4, 5, 6, 7, 8], {"seed": seed}

    monkeypatch.setattr(matrix, "_final_sequence_solver", lambda method: fake_solver)
    matrix.solve_orders(tmp_path, levels=("low",))
    orders = matrix.solve_orders(tmp_path, levels=("medium",))

    assert calls == ["low", "medium"]
    assert set(orders[pipeline.pipeline_id]) == {"low", "medium"}
    payload = json.loads((tmp_path / "orders.json").read_text(encoding="utf-8"))
    assert set(payload["orders"][pipeline.pipeline_id]) == {"low", "medium"}


def test_e5_complete_rejects_wrong_step_distance(tmp_path):
    pipeline = next(item for item in matrix.PIPELINES if item.pipeline_id == "drm_ho")
    order = [1, 2, 3, 4, 5, 6, 7, 8]
    run = tmp_path / "run"
    config = _write_learning_run(run, pipeline, order)

    assert matrix._is_complete(run, pipeline, "low", order)
    config["dist_max"] = 0.002
    (run / "run_config.json").write_text(json.dumps(config), encoding="utf-8")
    assert not matrix._is_complete(run, pipeline, "low", order)


def test_capud_e5_completion_requires_capud_provenance(tmp_path):
    pipeline = next(
        item for item in matrix.PIPELINES
        if item.pipeline_id == "capud_g2a_tsp_ppo"
    )
    order = [1, 2, 3, 4, 5, 6, 7, 8]
    run = tmp_path / "capud"
    config = _write_learning_run(run, pipeline, order)
    assert matrix._is_complete(run, pipeline, "low", order)
    config["method"] = "ppo"
    (run / "run_config.json").write_text(json.dumps(config), encoding="utf-8")
    assert not matrix._is_complete(run, pipeline, "low", order)


def test_e5_completion_accepts_best_effort_incomplete_infeasible_checkpoint(tmp_path):
    pipeline = next(
        item for item in matrix.PIPELINES if item.pipeline_id == "eega_td3"
    )
    order = [1, 2, 3, 4, 5, 6, 7, 8]
    run = tmp_path / "eega"
    _write_learning_run(run, pipeline, order)
    payload = json.loads((run / "eval_history.json").read_text(encoding="utf-8"))
    assert payload["eval_best"]["mission_complete"] is False
    assert payload["eval_best"]["qos_feasible"] is False
    assert matrix._is_complete(run, pipeline, "low", order)


def test_e5_completion_rejects_pretraining_episode_as_eval_best(tmp_path):
    pipeline = next(
        item for item in matrix.PIPELINES if item.pipeline_id == "eega_td3"
    )
    order = [1, 2, 3, 4, 5, 6, 7, 8]
    run = tmp_path / "eega-pretrain-best"
    _write_learning_run(run, pipeline, order)
    payload = json.loads(
        (run / "eval_history.json").read_text(encoding="utf-8")
    )
    payload["eval_best"]["episode"] = 0
    (run / "eval_history.json").write_text(
        json.dumps(payload),
        encoding="utf-8",
    )

    assert not matrix._is_complete(run, pipeline, "low", order)


def test_e5_completion_rejects_old_d3qn_mapguide_pretraining(tmp_path):
    pipeline = next(
        item for item in matrix.PIPELINES if item.pipeline_id == "sa_d3qn"
    )
    order = [1, 2, 3, 4, 5, 6, 7, 8]
    run = tmp_path / "old-d3qn"
    config = _write_learning_run(run, pipeline, order)
    config["teacher"] = "mapguide"
    config["pretrain_demo_episodes"] = 40
    config["pretrain_updates"] = 20_000
    (run / "run_config.json").write_text(json.dumps(config), encoding="utf-8")
    assert not matrix._is_complete(run, pipeline, "low", order)


def test_e5_completion_accepts_uniform_heading_cone(tmp_path):
    pipeline = next(
        item for item in matrix.PIPELINES if item.pipeline_id == "capud_g2a_tsp_ppo"
    )
    order = [1, 2, 3, 4, 5, 6, 7, 8]
    run = tmp_path / "old-capud"
    config = _write_learning_run(run, pipeline, order)
    config["heading_representation"] = "target_bearing_residual"
    config["heading_residual_limit_deg"] = 30.0
    config["navigation_speed_floor_mps"] = 5.0
    config["random_heading_residual_init"] = True
    (run / "run_config.json").write_text(json.dumps(config), encoding="utf-8")
    assert matrix._is_complete(run, pipeline, "low", order)


def test_e5_completion_rejects_wrong_capud_heading_limit(tmp_path):
    pipeline = next(
        item for item in matrix.PIPELINES
        if item.pipeline_id == "capud_g2a_tsp_ppo"
    )
    order = [1, 2, 3, 4, 5, 6, 7, 8]
    run = tmp_path / "wrong-capud-limit"
    config = _write_learning_run(run, pipeline, order)
    config["heading_residual_limit_deg"] = 20.0
    (run / "run_config.json").write_text(json.dumps(config), encoding="utf-8")
    assert not matrix._is_complete(run, pipeline, "low", order)


def test_old_b20_deterministic_results_are_not_reused_for_b10():
    pipeline = next(
        item
        for item in matrix.PIPELINES
        if item.pipeline_id == "mco_astar_eeap_pso"
    )
    root = Path(__file__).resolve().parents[1] / "journal_results" / "v6-e5"
    for level in ("low", "medium", "high"):
        run = matrix.run_dir(root, pipeline, level)
        config = json.loads((run / "run_config.json").read_text(encoding="utf-8"))
        assert config["episodes"] == 0
        assert config["training_episodes"] == 0
        assert not matrix._is_complete(
            run,
            pipeline,
            level,
            config["order"],
        )
