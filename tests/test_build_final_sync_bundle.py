import json
from pathlib import Path

import numpy as np
import pytest

from build_final_sync_bundle import inspect_run, main, sha256_file
from evaluate_policy import STATE_SCHEMA, _map_hashes
from simulation_protocol import PROTOCOL


def _run_dir(tmp_path, *, algorithm="td3_bc", dist_max=None):
    run = tmp_path / "journal_results" / "final-v6" / "mac" / "E5" / "method"
    run = run / "baseline" / "low" / algorithm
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
        "state_schema": STATE_SCHEMA,
        "variant": "baseline",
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
    if algorithm == "d3qn":
        config.update(
            {
                "action_count": 33,
                "action_schema": "hover + 16 absolute headings at 10 and 20 m/s",
                "a2g_blind": False,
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

    assert record["run_id"].startswith("E5__method__low__td3_bc")
    assert record["actor"].name == "td3_bc_td3_actoreval_best.pth"
    assert record["actor_sha256"] == sha256_file(record["actor"])
    assert record["metrics"]["objective_s"] == pytest.approx(507.0)
    assert record["metrics"]["max_contiguous_outage_s"] == pytest.approx(1.38)


def test_inspect_run_rejects_wrong_dist_max(tmp_path):
    run = _run_dir(tmp_path, dist_max=0.002)

    with pytest.raises(ValueError, match="dist_max"):
        inspect_run(run, "mac")


def test_inspect_d3qn_uses_final_checkpoint_contract(tmp_path):
    run = _run_dir(tmp_path, algorithm="d3qn")

    record = inspect_run(run, "mac")

    assert record["actor"].name == "d3qn_eval_best.pt"
    assert record["actor_sha256"] == sha256_file(record["actor"])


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
