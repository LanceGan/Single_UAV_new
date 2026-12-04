from collections import Counter
from dataclasses import replace
import json

import numpy as np
import pytest

import run_final_mac_queue as queue
from final_launch_profiles import PROFILE_VERSION, get_profile
from simulation_protocol import PROTOCOL
from wu_dual_radio import WU_P3_ADAPTED_RSRP_THRESHOLD_DBM


def _orders():
    return {
        group: {
            level: {
                "order": [1, 8, 6, 5, 2, 7, 3, 4],
                "meta": {},
            }
            for level in ("low", "medium", "high")
        }
        for group in ("communication_tsp_ca_td3", "eega_td3")
    }


def _jobs(monkeypatch):
    monkeypatch.setattr(queue, "_orders", _orders)
    return queue.build_jobs("python3")


def test_mac_queue_has_exactly_nine_final_e5_jobs(monkeypatch):
    jobs = _jobs(monkeypatch)
    assert len(jobs) == 9
    assert Counter(job.group for job in jobs) == {"E5": 9}
    assert Counter(job.level for job in jobs) == {
        "low": 3,
        "medium": 3,
        "high": 3,
    }
    for job in jobs:
        if job.order is None:
            continue
        command = list(job.command)
        assert command[command.index("--total_steps") + 1] == str(
            PROTOCOL.horizon_steps
        )
        assert command[command.index("--episodes") + 1] == str(
            PROTOCOL.training_episodes
        )


def test_mac_queue_contains_only_final_e5_mac_owned_pipelines(monkeypatch):
    ids = {job.job_id for job in _jobs(monkeypatch)}
    assert any("communication_tsp" in job_id for job_id in ids)
    assert any("eega" in job_id for job_id in ids)
    assert any("wu_astar_pso" in job_id for job_id in ids)
    assert not any("weighted_tsp" in job_id for job_id in ids)
    assert not any("capud" in job_id.lower() for job_id in ids)


def test_mac_queue_uses_the_official_e5_output_and_order_root():
    assert queue.OUTPUT_ROOT.parts[-3:] == (
        "journal_results",
        "e5-official-v6-map-aware",
        "mac",
    )
    assert queue.ORDERS_PATH.parent.name == "e5-official-v6-map-aware"


def test_wu_jobs_delegate_order_search_to_wu_runner(monkeypatch):
    jobs = {
        job.level: job
        for job in _jobs(monkeypatch)
        if job.order is None
    }
    assert set(jobs) == {"low", "medium", "high"}
    for level, job in jobs.items():
        assert job.job_id == f"E5/wu_astar_pso/{level}"
        assert job.command[1].endswith("run_wu_astar_pso.py")
        assert job.command[job.command.index("--constraint_mode") + 1] == (
            "p3_budget"
        )
        assert job.command[
            job.command.index("--p_threshold_dbm") + 1
        ] == str(WU_P3_ADAPTED_RSRP_THRESHOLD_DBM)


def test_learning_jobs_use_the_frozen_profile(monkeypatch):
    jobs = _jobs(monkeypatch)
    ca = next(
        job for job in jobs
        if job.job_id.startswith("E5/communication_tsp")
    )
    eega = next(
        job for job in jobs if job.job_id.startswith("E5/eega")
    )

    ca_args = list(ca.command)
    assert ca.launch_profile == "ca_td3_repair"
    assert ca_args[ca_args.index("--algorithm") + 1] == "td3_bc"
    assert ca_args[ca_args.index("--heading_representation") + 1] == (
        "target_bearing_residual"
    )
    assert ca_args[ca_args.index("--heading_residual_limit_deg") + 1] == "30"
    assert ca_args[ca_args.index("--target_bearing_pretrain_updates") + 1] == (
        "0"
    )
    assert ca_args[ca_args.index("--target_bearing_anchor_weight") + 1] == "0"
    assert ca_args[ca_args.index("--navigation_speed_floor_mps") + 1] == "5"
    assert "--safe_navigation_pretraining" not in ca_args
    assert "--rollback_on_regression" in ca_args
    assert ca_args[ca_args.index("--acceptance_radius_m") + 1] == "10"
    assert ca_args[ca_args.index("--arrival_mode") + 1] == "endpoint"
    assert "--a2g_blind" not in ca_args

    eega_args = list(eega.command)
    assert eega.launch_profile == "eega_td3_repair"
    assert eega_args[eega_args.index("--algorithm") + 1] == "td3"
    assert eega_args[eega_args.index("--heading_residual_limit_deg") + 1] == "30"
    assert eega_args[eega_args.index("--target_bearing_pretrain_updates") + 1] == "0"
    assert eega_args[eega_args.index("--target_bearing_anchor_weight") + 1] == "0"
    assert "--safe_navigation_pretraining" not in eega_args
    assert "--rollback_on_regression" in eega_args
    assert eega_args[eega_args.index("--guide_prob") + 1] == "0"
    assert eega_args[eega_args.index("--bc_weight") + 1] == "0"
    assert "--a2g_blind" in eega_args


def _write_completed_run(job, root):
    run = replace(job, actual_run_dir=root)
    root.mkdir(parents=True)
    profile = get_profile(job.launch_profile)
    config = {
        "protocol_mode": "final",
        "protocol_version": PROTOCOL.version,
        "protocol": PROTOCOL.as_dict(),
        "algorithm": queue._command_value(job.command, "--algorithm"),
        "data_level": job.level,
        "order": list(job.order),
        "payloads_mb": PROTOCOL.payloads(job.level).tolist(),
        "episodes": int(queue._command_value(job.command, "--episodes")),
        "total_steps": int(queue._command_value(job.command, "--total_steps")),
        "seed": int(queue._command_value(job.command, "--seed")),
        "gamma": float(queue._command_value(job.command, "--gamma")),
        "outage_max_s": float(queue._command_value(job.command, "--outage_max_s")),
        "objective_w1": float(queue._command_value(job.command, "--objective_w1") or 0.5),
        "objective_w2": float(queue._command_value(job.command, "--objective_w2") or 0.5),
        "teacher": profile.teacher,
        "guide_prob": float(
            queue._command_value(job.command, "--guide_prob") or 0.0
        ),
        "guide_min_prob": float(
            queue._command_value(job.command, "--guide_min_prob") or 0.0
        ),
        "guided_warmup_episodes": int(
            queue._command_value(job.command, "--guided_warmup_episodes") or 0
        ),
        "bc_weight": float(queue._command_value(job.command, "--bc_weight") or 0.0),
        "bc_min_weight": float(
            queue._command_value(job.command, "--bc_min_weight") or 0.0
        ),
        "bc_decay_episodes": int(
            queue._command_value(job.command, "--bc_decay_episodes") or 0
        ),
        "demo_fraction": float(
            queue._command_value(job.command, "--demo_fraction") or 0.0
        ),
        "a2g_blind": "--a2g_blind" in job.command,
        "state_dim": profile.state_dim,
        "heading_representation": profile.heading_representation,
        "heading_residual_limit_deg": profile.heading_residual_limit_deg,
        "target_bearing_pretrain_updates": (
            profile.target_bearing_pretrain_updates
        ),
        "target_bearing_pretrain_samples": profile.target_bearing_pretrain_samples,
        "target_bearing_anchor_weight": profile.target_bearing_anchor_weight,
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
        "upload_delay_weight": profile.upload_delay_weight,
        "upload_rate_weight": profile.upload_rate_weight,
        "upload_rate_reference_mb_s": profile.upload_rate_reference_mb_s,
        "target_bearing_pretraining": {
            "updates": profile.target_bearing_pretrain_updates,
            "samples": profile.target_bearing_pretrain_samples,
        },
        "qos_enforcement": "continue",
        "qos_constraint": "max_contiguous_outage",
        "variant": profile.variant,
        "map_neighborhood_steps": profile.map_neighborhood_steps,
        "device": "cpu",
        "preflight_success": True,
        "allow_preflight_failure": False,
        "preflight_allowed_failure": False,
        "map_hashes": queue._map_hashes(),
        "dist_max": PROTOCOL.world_speed_max,
        "delta_t_s": PROTOCOL.delta_t_s,
        "bandwidth_mhz": PROTOCOL.bandwidth_mhz,
    }
    (root / "run_config.json").write_text(json.dumps(config), encoding="utf-8")
    (root / "eval_history.json").write_text(
        json.dumps(
            {
                "eval_best": {"episode": 25, "success": False},
                "history": [{"episode": 25, "success": False}],
            }
        ),
        encoding="utf-8",
    )
    np.savez(
        root / "training_history.npz",
        episode_rewards=np.zeros(PROTOCOL.training_episodes),
        episode_guided=np.zeros(PROTOCOL.training_episodes, dtype=bool),
    )
    return run, config


def test_complete_requires_exact_final_config(monkeypatch, tmp_path):
    job = _jobs(monkeypatch)[0]
    run, config = _write_completed_run(job, tmp_path / "run")

    assert queue.complete(run)
    payload = json.loads(
        (run.actual_run_dir / "eval_history.json").read_text(
            encoding="utf-8"
        )
    )
    payload["eval_best"]["episode"] = 0
    (run.actual_run_dir / "eval_history.json").write_text(
        json.dumps(payload),
        encoding="utf-8",
    )
    assert not queue.complete(run)

    config["dist_max"] = 0.002
    (run.actual_run_dir / "run_config.json").write_text(
        json.dumps(config), encoding="utf-8"
    )
    assert not queue.complete(run)


def test_complete_rejects_old_navigation_profile(monkeypatch, tmp_path):
    job = next(
        item
        for item in _jobs(monkeypatch)
        if item.launch_profile == "eega_td3_repair"
    )
    run, config = _write_completed_run(job, tmp_path / "run")

    assert queue.complete(run)
    config["a2g_blind"] = False
    (run.actual_run_dir / "run_config.json").write_text(
        json.dumps(config), encoding="utf-8"
    )
    assert not queue.complete(run)


def test_wu_completion_requires_protocol_metrics_and_eval_history(
    monkeypatch, tmp_path
):
    job = next(item for item in _jobs(monkeypatch) if item.order is None)
    run = replace(job, actual_run_dir=tmp_path / "run")
    run.actual_run_dir.mkdir(parents=True)
    config = {
        "protocol_mode": "final",
        "protocol_version": PROTOCOL.version,
        "protocol": PROTOCOL.as_dict(),
        "algorithm": "wu_astar_pso",
        "objective": "energy",
        "planning_rate_source": "none",
        "planning_a2g": False,
        "path_frozen_before_evaluation": True,
        "constraint_mode": "p3_budget",
        "map_settings": {
            "p_threshold_dbm": WU_P3_ADAPTED_RSRP_THRESHOLD_DBM,
            "association": "dual_quality",
        },
        "data_level": job.level,
        "order": [1, 2, 3, 4, 5, 6, 7, 8],
        "payloads_mb": PROTOCOL.payloads(job.level).tolist(),
        "episodes": 0,
        "training_episodes": 0,
        "total_steps": PROTOCOL.horizon_steps,
        "seed": PROTOCOL.training_seed,
        "variant": "baseline",
        "qos_enforcement": "continue",
        "qos_constraint": "max_contiguous_outage",
        "map_hashes": queue._map_hashes(),
        "dist_max": PROTOCOL.world_speed_max,
        "delta_t_s": PROTOCOL.delta_t_s,
    }
    (run.actual_run_dir / "run_config.json").write_text(
        json.dumps(config), encoding="utf-8"
    )
    (run.actual_run_dir / "eval_history.json").write_text(
        json.dumps(
            {
                "eval_best": {"mission_complete": False},
                "history": [{"episode": 0, "mission_complete": False}],
            }
        ),
        encoding="utf-8",
    )
    (run.actual_run_dir / "metrics.json").write_text("{}", encoding="utf-8")
    np.savez(run.actual_run_dir / "training_history.npz", deterministic=True)
    assert queue.complete(run)

    original_threshold = config["map_settings"]["p_threshold_dbm"]
    config["map_settings"]["p_threshold_dbm"] = -84.0
    (run.actual_run_dir / "run_config.json").write_text(
        json.dumps(config), encoding="utf-8"
    )
    assert not queue.complete(run)
    config["map_settings"]["p_threshold_dbm"] = original_threshold

    config["order"] = [1, 1, 2, 3, 4, 5, 6, 7]
    (run.actual_run_dir / "run_config.json").write_text(
        json.dumps(config), encoding="utf-8"
    )
    assert not queue.complete(run)


def test_plan_only_manifest_records_profile_provenance(
    monkeypatch, tmp_path, capsys
):
    jobs = _jobs(monkeypatch)
    monkeypatch.setattr(queue, "OUTPUT_ROOT", tmp_path / "mac")
    monkeypatch.setattr(
        "sys.argv",
        ["run_final_mac_queue.py", "--plan_only", "--job", jobs[0].job_id],
    )

    queue.main()

    payload = json.loads(capsys.readouterr().out)
    assert payload["launch_profile_version"] == PROFILE_VERSION
    job = payload["jobs"][0]
    if job["launch_profile"] is not None:
        assert job["launch_profile_metadata"]["version"] == PROFILE_VERSION


def test_queue_output_lock_rejects_duplicate_driver(tmp_path):
    lock = queue.acquire_output_lock(tmp_path)
    try:
        with pytest.raises(RuntimeError, match="already running"):
            queue.acquire_output_lock(tmp_path)
    finally:
        queue.release_output_lock(lock)

    second = queue.acquire_output_lock(tmp_path)
    queue.release_output_lock(second)
