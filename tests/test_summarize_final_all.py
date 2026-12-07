import csv
import json
from pathlib import Path

import numpy as np

import final_launch_profiles as launch_profiles
import summarize_final_all as summary
from simulation_protocol import PROTOCOL


def _config(algorithm="td3"):
    config = {
        "algorithm": algorithm,
        "base_agent": algorithm,
        "data_level": "low",
        "episodes": PROTOCOL.training_episodes,
        "map_hashes": summary._map_hashes(),
        "order": list(range(1, 9)),
        "outage_max_s": PROTOCOL.outage_budget_s,
        "payloads_mb": PROTOCOL.payloads("low").tolist(),
        "total_steps": PROTOCOL.horizon_steps,
        "delta_t_s": PROTOCOL.delta_t_s,
        "dist_max": PROTOCOL.world_speed_max,
        "bandwidth_mhz": PROTOCOL.bandwidth_mhz,
        "qos_enforcement": "continue",
        "qos_constraint": "max_contiguous_outage",
        "outage_probability_threshold": PROTOCOL.outage_probability_threshold,
        "protocol_mode": "final",
        "protocol_version": PROTOCOL.version,
        "protocol": PROTOCOL.as_dict(),
        "seed": PROTOCOL.training_seed,
        "device": "cpu",
        "objective_w1": 0.5,
        "objective_w2": 0.5,
    }
    try:
        profile = launch_profiles.get_profile_for_algorithm(algorithm)
    except ValueError:
        return config
    config.update(
        {
            "a2g_blind": profile.a2g_blind,
            "state_dim": profile.state_dim,
            "heading_representation": profile.heading_representation,
            "heading_residual_limit_deg": profile.heading_residual_limit_deg,
            "target_bearing_pretrain_updates": (
                profile.target_bearing_pretrain_updates
            ),
            "target_bearing_pretrain_samples": (
                profile.target_bearing_pretrain_samples
            ),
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
            "target_bearing_pretraining": {
                "updates": profile.target_bearing_pretrain_updates,
                "samples": profile.target_bearing_pretrain_samples,
            },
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
    return config


def _run(root: Path, relative: str, *, algorithm="td3"):
    run = root / relative
    run.mkdir(parents=True)
    config = _config(algorithm)
    (run / "run_config.json").write_text(json.dumps(config), encoding="utf-8")
    (run / "eval_history.json").write_text(
        json.dumps(
            {
                "eval_best": {
                    "episode": 25,
                    "success": True,
                    "mission_complete": True,
                    "qos_feasible": True,
                    "termination_reason": "success",
                    "task_time_s": 480.0,
                    "transmission_delay_s": 20.0,
                    "max_contiguous_outage_s": 1.2,
                    "total_outage_time_s": 40.0,
                    "visited_inspection_points": 8,
                    "uploaded_mb": 450.0,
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
    models = run / "models"
    models.mkdir()
    (models / "td3_td3_actoreval_best.pth").write_bytes(b"actor")
    return run


def test_inspect_valid_final_run(tmp_path):
    run = _run(tmp_path, "E5/method/baseline/low/td3")
    record = summary.inspect_run(run)

    assert record["group"] == "E5"
    assert record["method"] == "method"
    assert record["status"] == "valid_qos_feasible"
    assert record["objective_s"] == 500.0
    assert record["actor_sha256"]
    assert record["training_episodes"] == PROTOCOL.training_episodes


def test_inspect_rejects_wrong_step_distance(tmp_path):
    run = _run(tmp_path, "E5/method/baseline/low/td3")
    config = json.loads((run / "run_config.json").read_text())
    config["dist_max"] = 0.002
    (run / "run_config.json").write_text(json.dumps(config), encoding="utf-8")

    record = summary.inspect_run(run)

    assert record["status"] == "invalid_config"
    assert "dist_max" in record["status_reason"]


def test_default_roots_use_official_e5_output_only():
    roots = {str(path) for path in summary.DEFAULT_ROOTS}
    assert any(
        path.endswith(
            "journal_results/e5-official-v12-common-guidance"
        )
        for path in roots
    )
    assert not any(path.endswith("journal_results/v6-e5") for path in roots)


def test_machine_scoped_e5_path_keeps_pipeline_method_name(tmp_path):
    run = _run(
        tmp_path,
        "e5-official-v2/mac/eega_td3/baseline/low/td3",
    )

    record = summary.inspect_run(run)

    assert record["group"] == "E5"
    assert record["method"] == "eega_td3"


def test_inspect_rejects_stale_e5_launch_profile(tmp_path):
    run = _run(
        tmp_path,
        "e5-official-v2/eega_td3/baseline/low/td3",
    )
    config = json.loads((run / "run_config.json").read_text())
    config["a2g_blind"] = False
    (run / "run_config.json").write_text(
        json.dumps(config),
        encoding="utf-8",
    )

    record = summary.inspect_run(run)

    assert record["status"] == "invalid_config"
    assert "launch profile" in record["status_reason"]


def test_assisted_and_deterministic_metadata_are_preserved(tmp_path):
    assisted = _run(tmp_path, "E2/priga/low")
    external_actor = tmp_path / "shared_actor.pth"
    external_actor.write_bytes(b"shared-actor")
    config = json.loads((assisted / "run_config.json").read_text())
    config.update(
        {
            "episodes": 0,
            "training_episodes": 0,
            "replay_episodes": 1,
            "actor_assisted": True,
            "pure_actor_result": False,
            "method": "Proposed PRIGA",
            "inspection_order": list(range(1, 9)),
            "actor_checkpoint": str(external_actor),
        }
    )
    (assisted / "run_config.json").write_text(json.dumps(config), encoding="utf-8")

    deterministic = tmp_path / "E1/mco_fixed_priga/low"
    deterministic.mkdir(parents=True)
    mco_config = _config("mco_deterministic")
    mco_config.update({"episodes": 0, "training_episodes": 0})
    (deterministic / "run_config.json").write_text(
        json.dumps(mco_config), encoding="utf-8"
    )
    (deterministic / "eval_history.json").write_text(
        json.dumps(
            {
                "eval_best": {
                    "success": True,
                    "mission_complete": True,
                    "qos_feasible": True,
                    "termination_reason": "success",
                    "task_time_s": 400.0,
                    "transmission_delay_s": 20.0,
                },
                "history": [],
            }
        ),
        encoding="utf-8",
    )
    (deterministic / "metrics.json").write_text("{}", encoding="utf-8")
    (deterministic / "training_history.npz").write_bytes(b"history")

    assisted_record = summary.inspect_run(assisted)
    deterministic_record = summary.inspect_run(deterministic)

    assert assisted_record["actor_assisted"] is True
    assert assisted_record["training_episodes"] == 0
    assert assisted_record["actor_path"] == str(external_actor.resolve())
    assert deterministic_record["deterministic"] is True
    assert deterministic_record["training_episodes"] == 0


def test_discovery_excludes_archived_and_writes_json_csv(tmp_path):
    valid = _run(tmp_path / "results", "E5/method/baseline/low/td3")
    archived = _run(tmp_path / "results", "aborted/E5/method/baseline/low/td3")
    assert archived.is_dir()

    payload = summary.build_summary((tmp_path / "results",))
    json_path, csv_path = summary.write_summary(payload, tmp_path / "out")

    assert valid.resolve() == Path(payload["records"][0]["source_path"])
    assert payload["record_count"] == 1
    with csv_path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 1
    assert rows[0]["actor_assisted"] == "False"
    assert rows[0]["deterministic"] == "False"
    assert json.loads(json_path.read_text())["schema"] == "final-all-summary-v1"
