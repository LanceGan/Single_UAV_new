import json

import numpy as np

import final_launch_profiles as launch_profiles
from run_final_e5 import PIPELINES, run_dir
from simulation_protocol import PROTOCOL
import summarize_final_e5 as summary


def _config(profile):
    return {
        "protocol_version": PROTOCOL.version,
        "algorithm": profile.algorithm,
        "a2g_blind": profile.a2g_blind,
        "state_dim": profile.state_dim,
        "heading_representation": profile.heading_representation,
        "heading_residual_limit_deg": profile.heading_residual_limit_deg,
        "target_bearing_pretrain_updates": profile.target_bearing_pretrain_updates,
        "target_bearing_pretrain_samples": profile.target_bearing_pretrain_samples,
        "target_bearing_anchor_weight": profile.target_bearing_anchor_weight,
        "variant": profile.variant,
        "map_neighborhood_steps": profile.map_neighborhood_steps,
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
        "order": list(range(1, 9)),
        "payloads_mb": PROTOCOL.payloads("low").tolist(),
        "episodes": PROTOCOL.training_episodes,
        "map_hashes": summary._protocol_map_hashes(),
    }


def _write_run(tmp_path, profile):
    pipeline = next(item for item in PIPELINES if item.pipeline_id == "drm_ho")
    run = run_dir(tmp_path, pipeline, "low")
    run.mkdir(parents=True)
    config = _config(profile)
    (run / "run_config.json").write_text(
        json.dumps(config),
        encoding="utf-8",
    )
    (run / "eval_history.json").write_text(
        json.dumps(
            {
                "eval_best": {
                    "episode": 25,
                    "mission_complete": False,
                    "qos_feasible": False,
                    "termination_reason": "timeout",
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
    return pipeline, run, config


def test_default_summary_root_is_official_e5_output():
    assert summary.DEFAULT_OUTPUT_ROOT.name == (
        "e5-official-v12-common-guidance"
    )


def test_e5_summary_accepts_best_effort_eval_best(tmp_path):
    pipeline, run, _ = _write_run(tmp_path, launch_profiles.DRM_HO_PROFILE)

    record = summary._read_result(pipeline, "low", tmp_path)

    assert record["status"] == "timeout"
    assert record["mission_complete"] is False
    assert record["feasible"] is False
    assert record["source_path"] == str(run)


def test_e5_summary_rejects_stale_launch_profile(tmp_path):
    profile = launch_profiles.DRM_HO_PROFILE
    pipeline, run, config = _write_run(tmp_path, profile)
    config["a2g_blind"] = True
    (run / "run_config.json").write_text(
        json.dumps(config),
        encoding="utf-8",
    )

    record = summary._read_result(pipeline, "low", tmp_path)

    assert record["status"] == "invalid_launch_profile"
