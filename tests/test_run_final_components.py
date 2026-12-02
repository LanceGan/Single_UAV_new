import json
from collections import Counter

import numpy as np

import run_final_components as components
from simulation_protocol import PROTOCOL


def _orders():
    return {
        "drm_ho": {
            level: {"order": [1, 2, 7, 3, 4, 5, 6, 8], "meta": {}}
            for level in ("low", "medium", "high")
        },
        "distance_tsp_ca_td3": {
            level: {"order": [1, 2, 7, 3, 4, 5, 6, 8], "meta": {}}
            for level in ("low", "medium", "high")
        },
    }


def _jobs(monkeypatch, tmp_path):
    monkeypatch.setattr(components, "load_orders", _orders)
    return components.build_jobs(
        python="python3",
        base=tmp_path,
        groups=("E1", "E1_MCO", "E3", "E4A"),
        device="cpu",
    )


def test_component_runner_covers_expected_30_jobs(monkeypatch, tmp_path):
    jobs = _jobs(monkeypatch, tmp_path)

    assert len(jobs) == 30
    assert Counter(job.group for job in jobs) == {
        "E1": 9,
        "E1_MCO": 3,
        "E3": 6,
        "E4A": 12,
    }
    assert Counter(job.trainer for job in jobs if job.group == "E1") == {
        "ca_td3": 3,
        "d3qn": 3,
        "ppo": 3,
    }
    assert Counter(
        job.trainer for job in jobs if job.group == "E1_MCO"
    ) == {
        "deterministic_mco": 3,
    }


def test_e1_ppo_is_a_clean_baseline(monkeypatch, tmp_path):
    job = next(
        item
        for item in _jobs(monkeypatch, tmp_path)
        if item.job_id == "E1/ppo/low"
    )
    command = list(job.command)

    assert command[command.index("--teacher") + 1] == "none"
    assert command[command.index("--pretrain_demo_episodes") + 1] == "0"
    assert command[command.index("--pretrain_updates") + 1] == "0"
    assert command[command.index("--guide_prob") + 1] == "0"
    assert command[command.index("--guide_min_prob") + 1] == "0"


def test_e3_contains_visible_and_blind_runs(monkeypatch, tmp_path):
    jobs = {
        job.job_id: job
        for job in _jobs(monkeypatch, tmp_path)
        if job.group == "E3" and job.level == "low"
    }

    assert "--a2g_blind" in jobs["E3/distance_tsp_blind/low"].command
    assert "--a2g_blind" not in jobs["E3/distance_tsp_visible/low"].command


def test_e4a_has_all_budgets_and_explicit_override(monkeypatch, tmp_path):
    jobs = [
        job
        for job in _jobs(monkeypatch, tmp_path)
        if job.group == "E4A" and job.level == "low"
    ]

    assert len(jobs) == 4
    assert {
        float(job.command[job.command.index("--outage_max_s") + 1])
        for job in jobs
    } == {3.0, 4.0, 6.0, 8.0}
    assert all("--allow_qos_budget_override" in job.command for job in jobs)


class _History:
    files = ("episode_rewards", "episode_guided")

    def __getitem__(self, key):
        if key == "episode_rewards":
            return np.zeros(PROTOCOL.training_episodes)
        if key == "episode_guided":
            return np.zeros(PROTOCOL.training_episodes, dtype=bool)
        raise KeyError(key)


def _valid_config(job):
    return {
        "protocol_mode": "final",
        "protocol_version": PROTOCOL.version,
        "protocol": PROTOCOL.as_dict(),
        "data_level": job.level,
        "order": list(job.order),
        "payloads_mb": PROTOCOL.payloads(job.level).tolist(),
        "seed": PROTOCOL.training_seed,
        "map_hashes": components._map_hashes(),
        "dist_max": PROTOCOL.world_speed_max,
        "delta_t_s": PROTOCOL.delta_t_s,
        "bandwidth_mhz": PROTOCOL.bandwidth_mhz,
        "qos_enforcement": "continue",
        "qos_constraint": "max_contiguous_outage",
        "algorithm": "td3_bc",
        "episodes": PROTOCOL.training_episodes,
        "total_steps": PROTOCOL.horizon_steps,
        "gamma": PROTOCOL.gamma,
        "objective_w1": 0.5,
        "objective_w2": 0.5,
        "variant": "baseline",
        "preflight_success": True,
        "allow_preflight_failure": False,
        "preflight_allowed_failure": False,
        "outage_max_s": PROTOCOL.outage_budget_s,
        "allow_qos_budget_override": False,
        "device": "cpu",
        "teacher": "mapguide",
        "guide_prob": 0.5,
        "guide_min_prob": 0.5,
        "bc_weight": 1.0,
        "bc_min_weight": 0.25,
        "bc_decay_episodes": 600,
        "demo_fraction": 0.25,
        "a2g_blind": False,
    }


def test_completed_job_validation_rejects_wrong_step_distance(monkeypatch, tmp_path):
    job = next(
        item
        for item in _jobs(monkeypatch, tmp_path)
        if item.job_id == "E1/ca_td3/low"
    )
    config = _valid_config(job)
    eval_payload = {"eval_best": {"episode": 25}, "history": [{"episode": 25}]}

    assert components.validate_completed_job(
        job, config, eval_payload, _History()
    )
    config["dist_max"] = 0.002
    assert not components.validate_completed_job(
        job, config, eval_payload, _History()
    )
