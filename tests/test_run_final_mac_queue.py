from collections import Counter
from dataclasses import replace
import json

import numpy as np
import pytest

import run_final_mac_queue as queue
from simulation_protocol import PROTOCOL


def test_mac_queue_has_exactly_fifteen_training_jobs():
    jobs = queue.build_jobs("python3")
    assert len(jobs) == 15
    assert Counter(job.group for job in jobs) == {"E5": 9, "E4B": 6}
    assert Counter(job.level for job in jobs) == {
        "low": 5,
        "medium": 5,
        "high": 5,
    }
    for job in jobs:
        command = list(job.command)
        assert command[command.index("--total_steps") + 1] == str(
            PROTOCOL.horizon_steps
        )
        assert command[command.index("--episodes") + 1] == str(
            PROTOCOL.training_episodes
        )


def test_mac_queue_contains_only_planned_original_baselines():
    ids = {job.job_id for job in queue.build_jobs("python3")}
    assert any("communication_tsp" in job_id for job_id in ids)
    assert any("eega" in job_id for job_id in ids)
    assert any("weighted_tsp" in job_id for job_id in ids)
    assert not any("wu_" in job_id.lower() for job_id in ids)
    assert not any("capud" in job_id.lower() for job_id in ids)


def test_weight_scan_uses_exact_weights_and_same_priga_order():
    jobs = {
        job.job_id: job
        for job in queue.build_jobs("python3")
        if job.group == "E4B"
    }
    for level in ("low", "medium", "high"):
        heavy_time = jobs[f"E4B/w80-20/{level}"]
        heavy_delay = jobs[f"E4B/w20-80/{level}"]
        assert heavy_time.order == heavy_delay.order
        assert heavy_time.command[heavy_time.command.index("--objective_w1") + 1] == "0.8"
        assert heavy_time.command[heavy_time.command.index("--objective_w2") + 1] == "0.2"
        assert heavy_delay.command[heavy_delay.command.index("--objective_w1") + 1] == "0.2"
        assert heavy_delay.command[heavy_delay.command.index("--objective_w2") + 1] == "0.8"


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


def test_complete_rejects_wrong_order_and_weight(tmp_path):
    job = next(item for item in queue.build_jobs("python3") if item.group == "E4B")
    run, config = _write_completed_run(job, tmp_path / "run")

    config["order"] = list(reversed(config["order"]))
    (run.actual_run_dir / "run_config.json").write_text(
        json.dumps(config), encoding="utf-8"
    )
    assert not queue.complete(run)

    config["order"] = list(job.order)
    config["objective_w1"] = 0.5
    config["objective_w2"] = 0.5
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
