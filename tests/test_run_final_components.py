import json
from collections import Counter

import numpy as np

import final_launch_profiles as launch_profiles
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
        "capud_ppo": 3,
    }
    assert Counter(
        job.trainer for job in jobs if job.group == "E1_MCO"
    ) == {
        "deterministic_mco": 3,
    }


def test_e1_capud_is_a_clean_final_baseline(monkeypatch, tmp_path):
    job = next(
        item
        for item in _jobs(monkeypatch, tmp_path)
        if item.job_id == "E1/capud_ppo/low"
    )
    command = list(job.command)

    assert command[command.index("--teacher") + 1] == "none"
    assert command[command.index("--variant") + 1] == "baseline"
    assert command[command.index("--heading_representation") + 1] == (
        "target_bearing_residual"
    )
    assert command[command.index("--heading_residual_limit_deg") + 1] == "30"
    assert command[command.index("--navigation_speed_floor_mps") + 1] == "10"
    assert command[command.index("--target_bearing_pretrain_updates") + 1] == "0"
    assert command[command.index("--target_bearing_anchor_weight") + 1] == "0"
    assert job.actual_run_dir.name == "ppo"


def test_e1_ca_uses_dual_map_lookahead_without_pretraining(monkeypatch, tmp_path):
    job = next(
        item
        for item in _jobs(monkeypatch, tmp_path)
        if item.job_id == "E1/ca_td3/low"
    )
    command = list(job.command)

    assert command[command.index("--heading_representation") + 1] == (
        "target_bearing_residual"
    )
    assert command[command.index("--heading_residual_limit_deg") + 1] == "30"
    assert command[command.index("--target_bearing_pretrain_updates") + 1] == "0"
    assert command[command.index("--target_bearing_pretrain_samples") + 1] == "0"
    assert command[command.index("--target_bearing_anchor_weight") + 1] == "0"
    assert command[command.index("--variant") + 1] == "AB"
    assert command[command.index("--map_neighborhood_steps") + 1] == "5"
    assert command[command.index("--acceptance_radius_m") + 1] == "10"
    assert command[command.index("--arrival_mode") + 1] == "endpoint"
    assert "--a2g_blind" not in command


def test_e1_d3qn_drops_old_mapguide_pretraining(monkeypatch, tmp_path):
    job = next(
        item
        for item in _jobs(monkeypatch, tmp_path)
        if item.job_id == "E1/d3qn/low"
    )
    command = list(job.command)

    assert job.a2g_blind is True
    assert command[command.index("--teacher") + 1] == "none"
    assert command[command.index("--pretrain_demo_episodes") + 1] == "0"
    assert command[command.index("--pretrain_updates") + 1] == "0"
    assert command[command.index("--target_bearing_pretrain_updates") + 1] == "0"
    assert command[command.index("--target_bearing_anchor_weight") + 1] == "0"
    assert command[command.index("--learning_rate") + 1] == "0.0001"
    assert command[command.index("--navigation_heading_limit_deg") + 1] == "30"
    assert "--rollback_on_regression" not in command
    assert command[command.index("--epsilon_start") + 1] == "1"
    assert command[command.index("--epsilon_end") + 1] == "0.05"
    assert "--a2g_blind" in command


def test_e3_contains_visible_and_blind_runs(monkeypatch, tmp_path):
    jobs = {
        job.job_id: job
        for job in _jobs(monkeypatch, tmp_path)
        if job.group == "E3" and job.level == "low"
    }

    assert "--a2g_blind" in jobs["E3/distance_tsp_blind/low"].command
    assert "--a2g_blind" not in jobs["E3/distance_tsp_visible/low"].command
    assert jobs["E3/distance_tsp_blind/low"].launch_profile == "ca_td3_blind"
    assert (
        jobs["E3/distance_tsp_visible/low"].launch_profile
        == "ca_td3_repair"
    )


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
    profile = components._job_profile(job)
    assert profile is not None
    config = {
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
        "algorithm": profile.algorithm,
        "episodes": PROTOCOL.training_episodes,
        "total_steps": PROTOCOL.horizon_steps,
        "gamma": PROTOCOL.gamma,
        "objective_w1": 0.5,
        "objective_w2": 0.5,
        "variant": profile.variant,
        "map_neighborhood_steps": profile.map_neighborhood_steps,
        "preflight_success": True,
        "allow_preflight_failure": False,
        "preflight_allowed_failure": False,
        "outage_max_s": PROTOCOL.outage_budget_s,
        "allow_qos_budget_override": False,
        "device": "cpu",
        "a2g_blind": profile.a2g_blind,
        "state_dim": profile.state_dim,
        "heading_representation": profile.heading_representation,
        "heading_residual_limit_deg": profile.heading_residual_limit_deg,
        "target_bearing_pretrain_updates": profile.target_bearing_pretrain_updates,
        "target_bearing_pretrain_samples": profile.target_bearing_pretrain_samples,
        "target_bearing_anchor_weight": profile.target_bearing_anchor_weight,
        "navigation_speed_floor_mps": (
            profile.navigation_speed_floor_mps
        ),
        "navigation_goal_radius_m": profile.navigation_goal_radius_m,
        "safe_navigation_pretraining": (
            profile.safe_navigation_pretraining
        ),
        "rollback_on_regression": profile.rollback_on_regression,
        "actor_learning_rate": profile.actor_learning_rate,
        "critic_learning_rate": profile.critic_learning_rate,
        "actor_update_frequency": profile.actor_update_frequency,
        "acceptance_radius_m": profile.acceptance_radius_m,
        "arrival_mode": profile.arrival_mode,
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
    if profile.algorithm == "d3qn":
        config.update(
            {
                "pretrain_demo_episodes": profile.pretrain_demo_episodes,
                "pretrain_updates": profile.pretrain_updates,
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
                "mapguide_navigation_pretrain_trajectories": 0,
                "mapguide_navigation_pretrain_updates": 0,
                "learning_rate": profile.learning_rate,
                "navigation_heading_limit_deg": (
                    profile.navigation_heading_limit_deg
                ),
            }
        )
    elif profile.algorithm == "ppo":
        config.update(
            {
                "navigation_pretraining": {
                    "updates": profile.target_bearing_pretrain_updates,
                    "samples": profile.target_bearing_pretrain_samples,
                },
                "method": "capud_ppo",
                "capud_inspired": True,
                "capud_adaptation": {"source": "test"},
            }
        )
    return config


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


def test_completed_job_validation_rejects_stale_profile(monkeypatch, tmp_path):
    job = next(
        item
        for item in _jobs(monkeypatch, tmp_path)
        if item.job_id == "E1/d3qn/low"
    )
    config = _valid_config(job)
    eval_payload = {
        "eval_best": {
            "episode": 25,
            "mission_complete": False,
            "qos_feasible": False,
        },
        "history": [{"episode": 25}],
    }
    assert components.validate_completed_job(
        job, config, eval_payload, _History()
    )
    eval_payload["eval_best"]["episode"] = 0
    assert not components.validate_completed_job(
        job, config, eval_payload, _History()
    )
    eval_payload["eval_best"]["episode"] = 25

    config["teacher"] = "mapguide"
    config["pretrain_demo_episodes"] = 40
    config["pretrain_updates"] = 20_000
    assert not components.validate_completed_job(
        job, config, eval_payload, _History()
    )
