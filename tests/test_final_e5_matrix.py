from pathlib import Path
import json

import numpy as np

import run_final_e5 as matrix
from run_final_mco import FinalGridGraph
import final_sequences
from simulation_protocol import PROTOCOL


def test_final_e5_has_final_eight_pipelines():
    assert len(matrix.PIPELINES) == 8
    ids = {pipeline.pipeline_id for pipeline in matrix.PIPELINES}
    assert ids == {
        "drm_ho",
        "distance_tsp_ca_td3",
        "communication_tsp_ca_td3",
        "mco_astar_eeap_pso",
        "eega_td3",
        "capud_priga_ppo",
        "sa_d3qn",
        "wu_astar_pso",
    }
    assert not any("transformer" in value.lower() for value in ids)
    assert "weighted_tsp_td3" not in ids
    assert "drl_sa" not in ids


def test_default_e5_selection_excludes_shared_training_and_can_include_them():
    default = {pipeline.pipeline_id for pipeline in matrix.select_pipelines()}
    shared = {"drm_ho", "distance_tsp_ca_td3", "capud_priga_ppo"}

    assert default.isdisjoint(shared)
    assert len(default) == 5
    assert {
        pipeline.pipeline_id
        for pipeline in matrix.select_pipelines(include_shared=True)
    } == {pipeline.pipeline_id for pipeline in matrix.PIPELINES}


def test_shared_e5_run_dirs_resolve_to_component_outputs(tmp_path):
    drm = next(item for item in matrix.PIPELINES if item.pipeline_id == "drm_ho")
    distance = next(
        item for item in matrix.PIPELINES
        if item.pipeline_id == "distance_tsp_ca_td3"
    )
    capud = next(
        item for item in matrix.PIPELINES
        if item.pipeline_id == "capud_priga_ppo"
    )

    assert matrix.run_dir(tmp_path, drm, "low", tmp_path / "components") == (
        tmp_path / "components/E1/ca_td3/baseline/low/td3_bc"
    )
    assert matrix.run_dir(tmp_path, distance, "low", tmp_path / "components") == (
        tmp_path / "components/E3/distance_tsp_visible/baseline/low/td3_bc"
    )
    assert matrix.run_dir(tmp_path, capud, "low", tmp_path / "components") == (
        tmp_path / "components/E1/capud_ppo/baseline/low/ppo"
    )

    orders = {
        drm.pipeline_id: {"low": {"order": [1, 2, 3, 4, 5, 6, 7, 8]}},
        distance.pipeline_id: {
            "low": {"order": [1, 2, 3, 4, 5, 6, 7, 8]}
        },
    }
    jobs = matrix.jobs_for(
        tmp_path / "E5",
        orders,
        "python3",
        levels=("low",),
        pipelines=(drm, distance),
        component_root=tmp_path / "components",
    )
    assert all(job["command"] == [] for job in jobs)


def test_default_e5_queue_excludes_shared_component_jobs():
    selected = {
        pipeline.pipeline_id for pipeline in matrix.select_pipelines()
    }

    assert selected.isdisjoint(matrix.SHARED_PIPELINE_IDS)
    assert "communication_tsp_ca_td3" in selected
    assert "mco_astar_eeap_pso" in selected
    assert "wu_astar_pso" in selected
    assert "capud_priga_ppo" not in selected


def test_explicit_e5_selection_can_include_shared_components():
    selected = {
        pipeline.pipeline_id
        for pipeline in matrix.select_pipelines(("drm_ho",))
    }
    assert selected == {"drm_ho"}


def test_wu_e5_pipeline_leaves_order_and_search_to_wu_runner(tmp_path):
    pipeline = next(
        item for item in matrix.PIPELINES
        if item.pipeline_id == "wu_astar_pso"
    )
    command = matrix.build_command(
        pipeline=pipeline,
        level="low",
        order=None,
        output=matrix.run_dir(tmp_path, pipeline, "low"),
        base=tmp_path / pipeline.pipeline_id,
        python="python3",
    )
    assert command[1].endswith("run_wu_astar_pso.py")
    assert "--level" in command
    assert str(tmp_path / pipeline.pipeline_id) in command


def test_mco_final_grid_edge_is_exactly_one_world_move():
    graph = FinalGridGraph(PROTOCOL.world_length, PROTOCOL.world_speed_max)
    assert graph.spacing == 0.02
    assert graph.nx == graph.ny == 1001
    assert len(graph.positions) == 1001 * 1001


def test_ca_td3_matrix_command_records_frozen_parameters(tmp_path):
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
    assert "--episodes 3000" in text
    assert "--guide_min_prob 0.5" in text
    assert "--order 1,2,3,4,5,6,7,8" in text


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


def test_final_yang_order_uses_final_20_mps_speed():
    expected = {
        "low": [1, 2, 7, 3, 4, 5, 6, 8],
        "medium": [1, 2, 7, 3, 5, 4, 6, 8],
        "high": [2, 7, 3, 4, 5, 1, 6, 8],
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
    assert payload["cache_schema"] == matrix.ORDER_CACHE_SCHEMA
    assert orders[pipeline.pipeline_id]["low"]["order"] == [1, 2, 3, 4, 5, 6, 7, 8]


def test_e5_complete_rejects_wrong_step_distance(tmp_path):
    pipeline = next(item for item in matrix.PIPELINES if item.pipeline_id == "drm_ho")
    order = [1, 2, 3, 4, 5, 6, 7, 8]
    run = tmp_path / "run"
    run.mkdir()
    config = {
        "protocol_mode": "final",
        "protocol_version": PROTOCOL.version,
        "protocol": PROTOCOL.as_dict(),
        "algorithm": "td3_bc",
        "data_level": "low",
        "episodes": PROTOCOL.training_episodes,
        "total_steps": PROTOCOL.horizon_steps,
        "seed": PROTOCOL.training_seed,
        "gamma": PROTOCOL.gamma,
        "objective_w1": 0.5,
        "objective_w2": 0.5,
        "teacher": "mapguide",
        "guide_prob": 0.5,
        "guide_min_prob": 0.5,
        "bc_weight": 1.0,
        "bc_min_weight": 0.25,
        "bc_decay_episodes": 600,
        "demo_fraction": 0.25,
        "preflight_success": True,
        "allow_preflight_failure": False,
        "preflight_allowed_failure": False,
        "device": "cpu",
        "variant": "baseline",
        "qos_enforcement": "continue",
        "qos_constraint": "max_contiguous_outage",
        "order": order,
        "payloads_mb": PROTOCOL.payloads("low").tolist(),
        "map_hashes": matrix._protocol_map_hashes(),
        "dist_max": PROTOCOL.world_speed_max,
        "delta_t_s": PROTOCOL.delta_t_s,
    }
    (run / "run_config.json").write_text(json.dumps(config), encoding="utf-8")
    (run / "eval_history.json").write_text(
        json.dumps(
            {
                "eval_best": {"episode": 25, "success": False},
                "history": [{"episode": 25, "success": False}],
            }
        ),
        encoding="utf-8",
    )
    np.savez(
        run / "training_history.npz",
        episode_rewards=np.zeros(PROTOCOL.training_episodes),
        episode_guided=np.zeros(PROTOCOL.training_episodes, dtype=bool),
    )

    assert matrix._is_complete(run, pipeline, "low", order)
    config["dist_max"] = 0.002
    (run / "run_config.json").write_text(json.dumps(config), encoding="utf-8")
    assert not matrix._is_complete(run, pipeline, "low", order)


def test_capud_e5_completion_requires_capud_provenance(tmp_path):
    pipeline = next(
        item for item in matrix.PIPELINES
        if item.pipeline_id == "capud_priga_ppo"
    )
    order = [1, 2, 3, 4, 5, 6, 7, 8]
    run = tmp_path / "capud"
    run.mkdir()
    config = {
        "protocol_mode": "final",
        "protocol_version": PROTOCOL.version,
        "protocol": PROTOCOL.as_dict(),
        "algorithm": "ppo",
        "method": "capud_ppo",
        "capud_inspired": True,
        "capud_adaptation": {"source": "Oh et al.; P3 adaptation"},
        "data_level": "low",
        "episodes": PROTOCOL.training_episodes,
        "total_steps": PROTOCOL.horizon_steps,
        "seed": PROTOCOL.training_seed,
        "gamma": PROTOCOL.gamma,
        "objective_w1": 0.5,
        "objective_w2": 0.5,
        "teacher": "none",
        "guide_prob": 0.0,
        "guide_min_prob": 0.0,
        "a2g_blind": False,
        "preflight_success": True,
        "allow_preflight_failure": False,
        "preflight_allowed_failure": False,
        "variant": "baseline",
        "qos_enforcement": "continue",
        "qos_constraint": "max_contiguous_outage",
        "order": order,
        "payloads_mb": PROTOCOL.payloads("low").tolist(),
        "map_hashes": matrix._protocol_map_hashes(),
        "dist_max": PROTOCOL.world_speed_max,
        "delta_t_s": PROTOCOL.delta_t_s,
    }
    (run / "run_config.json").write_text(json.dumps(config), encoding="utf-8")
    (run / "eval_history.json").write_text(
        json.dumps(
            {
                "eval_best": {"episode": 25, "success": False},
                "history": [{"episode": 25, "success": False}],
            }
        ),
        encoding="utf-8",
    )
    np.savez(
        run / "training_history.npz",
        episode_rewards=np.zeros(PROTOCOL.training_episodes),
        episode_guided=np.zeros(PROTOCOL.training_episodes, dtype=bool),
    )
    assert matrix._is_complete(run, pipeline, "low", order)
    config["method"] = "ppo"
    (run / "run_config.json").write_text(json.dumps(config), encoding="utf-8")
    assert not matrix._is_complete(run, pipeline, "low", order)


def test_retained_deterministic_mco_results_record_zero_training_episodes():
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
        assert matrix._is_complete(run, pipeline, level, config["order"])
