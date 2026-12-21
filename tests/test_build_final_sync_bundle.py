import json
from pathlib import Path

import numpy as np
import pytest

from build_final_sync_bundle import inspect_run, main, sha256_file
from evaluate_d3qn import D3QN_G2A_STATE_SCHEMA
from evaluate_policy import (
    DUAL_LOOKAHEAD_STATE_SCHEMA,
    STATE_SCHEMA,
    _map_hashes,
)
from final_launch_profiles import (
    CA_TD3_PROFILE,
    PROFILE_VERSION,
    SA_D3QN_REPAIR_PROFILE,
)
from simulation_protocol import PROTOCOL


def _run_dir(tmp_path, *, algorithm="td3_bc", dist_max=None):
    profile = (
        SA_D3QN_REPAIR_PROFILE
        if algorithm == "d3qn"
        else CA_TD3_PROFILE
    )
    run = tmp_path / "journal_results" / "final-v6" / "mac" / "E5" / "method"
    run = run / profile.variant / "low" / algorithm
    run.mkdir(parents=True)
    config = {
        "algorithm": algorithm,
        "base_agent": "td3",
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
        "state_schema": (
            DUAL_LOOKAHEAD_STATE_SCHEMA
            if profile.variant == "AB"
            else STATE_SCHEMA
        ),
        "variant": profile.variant,
        "map_neighborhood_steps": profile.map_neighborhood_steps,
        "total_steps": PROTOCOL.horizon_steps,
        "qos_enforcement": "continue",
        "outage_probability_threshold": PROTOCOL.outage_probability_threshold,
        "protocol_mode": "final",
        "protocol_version": PROTOCOL.version,
        "protocol": PROTOCOL.as_dict(),
        "delta_t_s": PROTOCOL.delta_t_s,
        "dist_max": PROTOCOL.world_speed_max if dist_max is None else dist_max,
        "bandwidth_mhz": PROTOCOL.bandwidth_mhz,
        "seed": PROTOCOL.training_seed,
        "device": "cpu",
        "preflight_success": True,
        "preflight_allowed_failure": False,
        "sequence_method": "precomputed final order",
        "teacher": "mapguide",
        "guide_prob": 0.5,
        "guide_min_prob": 0.5,
        "objective_w1": 0.5,
        "objective_w2": 0.5,
    }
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
    if algorithm == "d3qn":
        config.update(
            {
                "action_count": 33,
                "action_schema": (
                    "hover (0 m/s) + 8 absolute headings at "
                    "5, 10, 15 and 20 m/s"
                ),
                "state_schema": D3QN_G2A_STATE_SCHEMA,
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
                "mapguide_navigation_pretrain_trajectories": (
                    profile.mapguide_navigation_pretrain_trajectories
                ),
                "mapguide_navigation_pretrain_updates": (
                    profile.mapguide_navigation_pretrain_updates
                ),
                "learning_rate": profile.learning_rate,
                "navigation_heading_limit_deg": (
                    profile.navigation_heading_limit_deg
                ),
                "rollback_on_regression": profile.rollback_on_regression,
            }
        )
    (run / "run_config.json").write_text(json.dumps(config), encoding="utf-8")
    (run / "eval_history.json").write_text(
        json.dumps(
            {
                "eval_best": {
                    "episode": 275,
                    "success": True,
                    "mission_complete": True,
                    "qos_feasible": True,
                    "task_time_s": 482.1,
                    "transmission_delay_s": 24.9,
                    "outage_time_s": 1.38,
                    "total_outage_time_s": 60.5,
                    "visited_inspection_points": 8,
                    "expected_inspection_points": 8,
                    "uploaded_mb": 450.0,
                    "expected_upload_mb": 450.0,
                    "termination_reason": "success",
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
    suffix = ".pt" if algorithm == "d3qn" else ".pth"
    prefix = "d3qn_eval_best" if algorithm == "d3qn" else "td3_bc_td3_actoreval_best"
    (models / f"{prefix}{suffix}").write_bytes(b"actor")
    return run


def test_inspect_run_records_actor_and_metrics(tmp_path):
    run = _run_dir(tmp_path)

    record = inspect_run(run, "mac")

    assert record["run_id"].startswith("E5__method__AB__low__td3_bc")
    assert record["actor"].name == "td3_bc_td3_actoreval_best.pth"
    assert record["actor_sha256"] == sha256_file(record["actor"])
    assert record["launch_profile"]["version"] == PROFILE_VERSION
    assert record["launch_profile"]["name"] == "ca_td3"
    assert record["metrics"]["objective_s"] == pytest.approx(507.0)
    assert record["metrics"]["max_contiguous_outage_s"] == pytest.approx(1.38)


def test_inspect_run_rejects_wrong_dist_max(tmp_path):
    run = _run_dir(tmp_path, dist_max=0.002)

    with pytest.raises(ValueError, match="dist_max"):
        inspect_run(run, "mac")


def test_inspect_run_rejects_wrong_launch_profile(tmp_path):
    run = _run_dir(tmp_path)
    config = json.loads((run / "run_config.json").read_text(encoding="utf-8"))
    config["a2g_blind"] = True
    (run / "run_config.json").write_text(json.dumps(config), encoding="utf-8")

    with pytest.raises(ValueError, match="frozen launch profile"):
        inspect_run(run, "mac")


def test_inspect_d3qn_uses_final_checkpoint_contract(tmp_path):
    run = _run_dir(tmp_path, algorithm="d3qn")

    record = inspect_run(run, "mac")

    assert record["actor"].name == "d3qn_eval_best.pt"
    assert record["actor_sha256"] == sha256_file(record["actor"])


def test_inspect_run_rejects_pretraining_episode_as_eval_best(tmp_path):
    run = _run_dir(tmp_path)
    payload = json.loads(
        (run / "eval_history.json").read_text(encoding="utf-8")
    )
    payload["eval_best"]["episode"] = 0
    (run / "eval_history.json").write_text(
        json.dumps(payload),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="online training episode"):
        inspect_run(run, "mac")


def test_cli_builds_bundle_and_rejects_conflicting_overwrite(tmp_path, capsys, monkeypatch):
    import build_final_sync_bundle as module

    run = _run_dir(tmp_path)
    output = tmp_path / "sync"
    monkeypatch.setattr("sys.argv", [
        "build_final_sync_bundle.py",
        "--machine", "mac",
        "--run", str(run),
        "--output-root", str(output),
    ])
    main()
    payload = json.loads(capsys.readouterr().out)
    bundle = Path(payload["bundles"][0]["bundle"])
    manifest = json.loads((bundle / "MANIFEST.json").read_text(encoding="utf-8"))
    assert manifest["schema"] == "final-sync-manifest-v1"
    assert manifest["launch_profile_version"] == PROFILE_VERSION
    assert manifest["launch_profile"]["name"] == "ca_td3"
    assert manifest["launch_profile_sha256"]
    assert manifest["actor"]["bundle_sha256"] == sha256_file(bundle / "actor_eval_best.pth")

    (run / "models" / "td3_bc_td3_actoreval_best.pth").write_bytes(b"different")
    monkeypatch.setattr("sys.argv", [
        "build_final_sync_bundle.py",
        "--machine", "mac",
        "--run", str(run),
        "--output-root", str(output),
    ])
    with pytest.raises(FileExistsError, match="different content"):
        main()


def test_cli_dry_run_does_not_write_bundle(tmp_path, capsys, monkeypatch):
    run = _run_dir(tmp_path)
    output = tmp_path / "sync"
    monkeypatch.setattr("sys.argv", [
        "build_final_sync_bundle.py",
        "--machine", "mac",
        "--run", str(run),
        "--output-root", str(output),
        "--dry-run",
    ])

    main()

    payload = json.loads(capsys.readouterr().out)
    assert payload["runs"][0]["actor_sha256"]
    assert not output.exists()
