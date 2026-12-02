from collections import Counter
from dataclasses import replace
import json

import numpy as np
import pytest

import run_final_mac_queue as queue
from simulation_protocol import PROTOCOL


def test_mac_queue_has_exactly_nine_final_e5_jobs():
    jobs = queue.build_jobs("python3")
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


def test_mac_queue_contains_only_final_e5_mac_owned_pipelines():
    ids = {job.job_id for job in queue.build_jobs("python3")}
    assert any("communication_tsp" in job_id for job_id in ids)
    assert any("eega" in job_id for job_id in ids)
    assert any("wu_astar_pso" in job_id for job_id in ids)
    assert not any("weighted_tsp" in job_id for job_id in ids)
    assert not any("capud" in job_id.lower() for job_id in ids)


def test_wu_jobs_delegate_order_search_to_wu_runner():
    jobs = {
        job.level: job
        for job in queue.build_jobs("python3")
        if job.order is None
    }
    assert set(jobs) == {"low", "medium", "high"}
    for level, job in jobs.items():
        assert job.job_id == f"E5/wu_astar_pso/{level}"
        assert job.command[1].endswith("run_wu_astar_pso.py")


def _write_completed_run(job, root):
    run = replace(job, actual_run_dir=root)
    root.mkdir(parents=True)
    guide_prob = float(queue._command_value(job.command, "--guide_prob") or 0.0)
    guide_min = float(queue._command_value(job.command, "--guide_min_prob") or 0.0)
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
        "guide_prob": guide_prob,
        "guide_min_prob": guide_min,
        "qos_enforcement": "continue",
        "qos_constraint": "max_contiguous_outage",
        "variant": "baseline",
        "device": "cpu",
        "preflight_success": True,
        "allow_preflight_failure": False,
        "preflight_allowed_failure": False,
        "map_hashes": queue._map_hashes(),
        "dist_max": PROTOCOL.world_speed_max,
        "delta_t_s": PROTOCOL.delta_t_s,
        "bandwidth_mhz": PROTOCOL.bandwidth_mhz,
    }
    if config["algorithm"] == "td3_bc":
        config.update(
            {
                "teacher": "mapguide",
                "bc_weight": 1.0,
                "bc_min_weight": 0.25,
                "bc_decay_episodes": 600,
                "demo_fraction": 0.25,
            }
        )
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


def test_complete_requires_exact_final_config(tmp_path):
    job = queue.build_jobs("python3")[0]
    run, config = _write_completed_run(job, tmp_path / "run")

    assert queue.complete(run)

    config["dist_max"] = 0.002
    (run.actual_run_dir / "run_config.json").write_text(
        json.dumps(config), encoding="utf-8"
    )
    assert not queue.complete(run)


def test_wu_completion_requires_protocol_metrics_and_eval_history(tmp_path):
    job = next(item for item in queue.build_jobs("python3") if item.order is None)
    run = replace(job, actual_run_dir=tmp_path / "run")
    run.actual_run_dir.mkdir(parents=True)
    config = {
        "protocol_mode": "final",
        "protocol_version": PROTOCOL.version,
        "protocol": PROTOCOL.as_dict(),
        "algorithm": "wu_astar_pso",
        "objective": "mission",
        "planning_rate_source": "g2a_rsrp",
        "planning_a2g": False,
        "path_frozen_before_evaluation": True,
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

    config["order"] = [1, 1, 2, 3, 4, 5, 6, 7]
    (run.actual_run_dir / "run_config.json").write_text(
        json.dumps(config), encoding="utf-8"
    )
    assert not queue.complete(run)


def test_queue_output_lock_rejects_duplicate_driver(tmp_path):
    lock = queue.acquire_output_lock(tmp_path)
    try:
        with pytest.raises(RuntimeError, match="already running"):
            queue.acquire_output_lock(tmp_path)
    finally:
        queue.release_output_lock(lock)

    second = queue.acquire_output_lock(tmp_path)
    queue.release_output_lock(second)
