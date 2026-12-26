import json

import numpy as np
import pytest

from jl_lookahead_scan_profiles import (
    ALL_PROFILES,
    DATA_LEVELS,
    DEFAULT_REFERENCE,
    EXPECTED_PAYLOADS_BY_LEVEL,
    FROZEN_ORDERS_BY_LEVEL,
    J_VALUES,
    L_VALUES,
    PROTOCOL_ICC,
    REFERENCE_PROFILES,
    TRAINING_PROFILES,
    get_profile,
    training_profiles_for_level,
)
import run_jl_lookahead_scan as runner


def test_matrix_matches_confirmed_j_and_l_values():
    assert J_VALUES == (4, 6, 8, 12, 16)
    assert L_VALUES == tuple(range(1, 11))
    coordinates = {
        (
            profile.lookahead_directions,
            profile.lookahead_samples,
        )
        for profile in ALL_PROFILES
    }
    assert coordinates == {
        *((j, 5) for j in J_VALUES),
        *((8, l) for l in L_VALUES),
    }
    assert len(ALL_PROFILES) == 14
    assert len(TRAINING_PROFILES) == 13
    assert [profile.profile_id for profile in REFERENCE_PROFILES] == [
        "J8_L5"
    ]
    assert sum(
        profile.training_episodes == 100
        for profile in TRAINING_PROFILES
    ) == 13


def test_icc_style_protocol_values_are_frozen():
    assert DATA_LEVELS == ("low", "medium", "high")
    assert PROTOCOL_ICC.delta_t_s == 0.5
    assert PROTOCOL_ICC.horizon_steps == 2000
    assert PROTOCOL_ICC.acceptance_radius_m == 20.0
    assert PROTOCOL_ICC.arrival_mode == "segment"
    assert DEFAULT_REFERENCE["lookahead_directions"] == 8
    assert DEFAULT_REFERENCE["lookahead_samples"] == 5
    assert sum(EXPECTED_PAYLOADS_BY_LEVEL["low"]) == 300.0
    assert sum(EXPECTED_PAYLOADS_BY_LEVEL["medium"]) == 700.0
    assert sum(EXPECTED_PAYLOADS_BY_LEVEL["high"]) == 1000.0
    assert FROZEN_ORDERS_BY_LEVEL["low"] == (1, 8, 6, 5, 3, 2, 7, 4)
    assert FROZEN_ORDERS_BY_LEVEL["medium"] == (1, 8, 6, 5, 4, 7, 2, 3)
    assert FROZEN_ORDERS_BY_LEVEL["high"] == (1, 8, 6, 5, 4, 7, 2, 3)


def test_high_runs_all_14_equal_budget_points(tmp_path):
    jobs = runner.build_jobs(
        output_root=tmp_path,
        level="high",
        device="cpu",
    )
    assert len(jobs) == 14
    assert {job.profile_id for job in jobs} == {
        profile.profile_id
        for profile in training_profiles_for_level("high")
    }
    assert "J8_L5" in {job.profile_id for job in jobs}
    assert all(job.level == "high" for job in jobs)
    assert all(job.episodes == 100 for job in jobs)
    j8_l5 = next(job for job in jobs if job.profile_id == "J8_L5")
    assert (
        j8_l5.command[j8_l5.command.index("--data_level") + 1]
        == "high"
    )


def test_high_manifest_marks_default_as_equal_budget_training(tmp_path):
    jobs = runner.build_jobs(
        output_root=tmp_path,
        level="high",
        device="cpu",
    )
    manifest = runner.build_manifest(jobs, device="cpu")
    assert manifest["data_level"] == "high"
    assert manifest["payloads_mb"] == list(
        EXPECTED_PAYLOADS_BY_LEVEL["high"]
    )
    assert manifest["scan"]["new_training_points"] == 14
    assert manifest["jobs"][0]["level"] == "high"
    assert manifest["default_reference"]["training_required"] is True
    assert "equal-budget" in manifest["training_contract"][
        "comparability_note"
    ]


def test_jobs_contain_13_medium_100_episode_runs(tmp_path):
    jobs = runner.build_jobs(output_root=tmp_path, device="mps")
    assert len(jobs) == 13
    assert all(job.level == "medium" for job in jobs)
    assert all(job.episodes == 100 for job in jobs)
    assert all(job.eval_interval == 25 for job in jobs)
    assert all(job.seed == 1 for job in jobs)
    assert all(
        job.command[job.command.index("--device") + 1] == "mps"
        for job in jobs
    )
    assert {job.profile_id for job in jobs} == {
        profile.profile_id for profile in TRAINING_PROFILES
    }


def test_commands_vary_only_j_and_l_and_use_v16_kinematics(tmp_path):
    jobs = runner.build_jobs(output_root=tmp_path, device="mps")
    normalized = {}
    for job in jobs:
        command = list(job.command)
        assert command[command.index("--total_steps") + 1] == "2000"
        assert command[command.index("--episodes") + 1] == "100"
        assert (
            command[command.index("--lookahead_directions") + 1]
            == str(job.lookahead_directions)
        )
        assert (
            command[command.index("--lookahead_samples") + 1]
            == str(job.lookahead_samples)
        )
        assert (
            command[command.index("--map_neighborhood_steps") + 1]
            == str(job.lookahead_samples)
        )
        assert (
            command[command.index("--acceptance_radius_m") + 1]
            == "20"
        )
        assert (
            command[command.index("--arrival_mode") + 1]
            == "segment"
        )
        assert (
            command[command.index("--exploration_strategy") + 1]
            == "icc_adaptive"
        )
        for flag in (
            "--lookahead_directions",
            "--lookahead_samples",
            "--map_neighborhood_steps",
            "--output_root",
        ):
            while flag in command:
                index = command.index(flag)
                del command[index : index + 2]
        normalized[job.profile_id] = command
    baseline = normalized["J4_L5"]
    assert all(value == baseline for value in normalized.values())


def test_manifest_records_mixed_default_reference(tmp_path):
    jobs = runner.build_jobs(output_root=tmp_path, device="cpu")
    manifest = runner.build_manifest(jobs, device="cpu")
    assert manifest["scan"]["unique_points"] == 14
    assert manifest["scan"]["new_training_points"] == 13
    assert manifest["scan"]["episodes_per_new_point"] == 100
    assert manifest["training_protocol"]["delta_t_s"] == 0.5
    assert manifest["training_protocol"]["horizon_steps"] == 2000
    assert manifest["default_reference"]["lookahead_directions"] == 8
    assert manifest["default_reference"]["lookahead_samples"] == 5
    assert (
        manifest["default_reference"]["protocol_version"]
        != PROTOCOL_ICC.version
    )
    assert len(manifest["profiles"]) == 14
    assert len(manifest["jobs"]) == 13
    assert "not retrained" in manifest["training_contract"][
        "baseline_reference"
    ]


def test_default_reference_is_not_launchable(tmp_path):
    with pytest.raises(ValueError, match="reference-only"):
        runner.build_jobs(
            output_root=tmp_path,
            profile_ids=("J8_L5",),
        )


def _write_fake_complete_run(job):
    job.run_dir.mkdir(parents=True)
    config = runner.expected_config_fields(job)
    (job.run_dir / "run_config.json").write_text(
        json.dumps(config),
        encoding="utf-8",
    )
    (job.run_dir / "eval_history.json").write_text(
        json.dumps(
            {
                "eval_best": {"episode": 100},
                "history": [{"episode": 100}],
            }
        ),
        encoding="utf-8",
    )
    np.savez(
        job.run_dir / "training_history.npz",
        episode_rewards=np.zeros(100),
    )
    checkpoint = (
        job.run_dir / "models" / "td3_bc_td3_actoreval_best.pth"
    )
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"test")


def test_inspect_existing_job_checks_config_and_artifacts(tmp_path):
    job = runner.build_jobs(
        output_root=tmp_path,
        profile_ids=("J6_L5",),
    )[0]
    assert runner.inspect_existing_job(job)["status"] == "missing"
    _write_fake_complete_run(job)
    assert runner.inspect_existing_job(job) == {
        "status": "complete",
        "missing": [],
    }

    config_path = job.run_dir / "run_config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    config["lookahead_directions"] = 4
    config_path.write_text(json.dumps(config), encoding="utf-8")
    result = runner.inspect_existing_job(job)
    assert result["status"] == "config_mismatch"
    assert "lookahead_directions" in result["mismatched_fields"]


def test_unknown_profile_is_rejected():
    with pytest.raises(ValueError, match="unknown J/L scan profile"):
        get_profile("J99_L5")
