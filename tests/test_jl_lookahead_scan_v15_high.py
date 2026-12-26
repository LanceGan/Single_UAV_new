import json

import numpy as np
import pytest

from jl_lookahead_scan_profiles import EXPECTED_PAYLOADS_BY_LEVEL
from simulation_protocol_v17_config import (
    PROTOCOL_VERSION as V17_PROTOCOL_VERSION,
)
from simulation_protocol_v15 import PROTOCOL_V15
import run_jl_lookahead_scan as runner


def test_high_formal_scan_has_14_equal_budget_points(tmp_path):
    jobs = runner.build_jobs(
        output_root=tmp_path,
        level="high",
        protocol_style="v15-formal",
        device="cpu",
    )
    assert len(jobs) == 14
    assert all(job.level == "high" for job in jobs)
    assert all(job.protocol_style == "v15-formal" for job in jobs)
    assert all(job.episodes == 100 for job in jobs)
    assert "J8_L5" in {job.profile_id for job in jobs}
    for job in jobs:
        assert job.run_dir == (
            tmp_path.resolve()
            / job.profile_id
            / "paper_lookahead"
            / "high"
            / "td3_bc"
        )
        assert (
            job.command[job.command.index("--output_root") + 1]
            == str(tmp_path.resolve() / job.profile_id)
        )


def test_high_formal_commands_use_v15_protocol(tmp_path):
    jobs = runner.build_jobs(
        output_root=tmp_path,
        level="high",
        protocol_style="v15-formal",
        device="cpu",
    )
    normalized = {}
    for job in jobs:
        command = list(job.command)
        assert command[command.index("--data_level") + 1] == "high"
        assert command[command.index("--episodes") + 1] == "100"
        assert command[command.index("--total_steps") + 1] == "10000"
        assert command[command.index("--acceptance_radius_m") + 1] == "10"
        assert command[command.index("--arrival_mode") + 1] == "endpoint"
        assert (
            command[command.index("--exploration_strategy") + 1]
            == "scheduled_adaptive"
        )
        assert (
            command[command.index("--a2g_potential_weight") + 1]
            == "5"
        )
        assert (
            command[command.index("--a2g_upload_margin_weight") + 1]
            == "20"
        )
        assert command[command.index("--upload_rate_weight") + 1] == "5"
        assert (
            command[command.index("--lookahead_directions") + 1]
            == str(job.lookahead_directions)
        )
        assert (
            command[command.index("--lookahead_samples") + 1]
            == str(job.lookahead_samples)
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


def test_high_formal_manifest_records_v15_profile(tmp_path):
    jobs = runner.build_jobs(
        output_root=tmp_path,
        level="high",
        protocol_style="v15-formal",
        device="cpu",
    )
    manifest = runner.build_manifest(jobs, device="cpu")
    assert manifest["protocol_style"] == "v15-formal"
    assert manifest["protocol_version"] == PROTOCOL_V15.version
    assert manifest["training_protocol"]["delta_t_s"] == 0.1
    assert manifest["training_protocol"]["horizon_steps"] == 10000
    assert manifest["training_protocol"]["acceptance_radius_m"] == 10.0
    assert manifest["training_protocol"]["arrival_mode"] == "endpoint"
    assert manifest["payloads_mb"] == list(
        EXPECTED_PAYLOADS_BY_LEVEL["high"]
    )
    assert manifest["scan"]["new_training_points"] == 14
    assert manifest["base_profile"]["map_neighborhood_steps"] == 5
    assert "V15 formal" in manifest["training_contract"]["configuration"]


def test_halfstep_changes_only_v15_slot_and_horizon(tmp_path):
    jobs = runner.build_jobs(
        output_root=tmp_path,
        level="high",
        protocol_style="v15-formal-halfstep",
        device="cpu",
    )
    assert len(jobs) == 14
    for job in jobs:
        command = list(job.command)
        assert command[command.index("--episodes") + 1] == "100"
        assert command[command.index("--total_steps") + 1] == "2000"
        assert command[command.index("--acceptance_radius_m") + 1] == "10"
        assert command[command.index("--arrival_mode") + 1] == "endpoint"
        assert (
            command[command.index("--exploration_strategy") + 1]
            == "scheduled_adaptive"
        )
        assert (
            command[command.index("--a2g_potential_weight") + 1]
            == "5"
        )
        assert (
            command[command.index("--a2g_upload_margin_weight") + 1]
            == "20"
        )
        assert command[command.index("--upload_rate_weight") + 1] == "5"
        assert "--save_eval_checkpoints" in command
    manifest = runner.build_manifest(jobs, device="cpu")
    assert manifest["protocol_style"] == "v15-formal-halfstep"
    assert manifest["protocol_version"] == V17_PROTOCOL_VERSION
    assert manifest["training_protocol"]["delta_t_s"] == 0.5
    assert manifest["training_protocol"]["horizon_steps"] == 2000
    assert manifest["training_protocol"]["mission_horizon_s"] == 1000.0
    assert manifest["training_protocol"]["acceptance_radius_m"] == 10.0
    assert manifest["training_protocol"]["arrival_mode"] == "endpoint"
    assert (
        manifest["training_protocol"]["payload_high_mb"]
        == PROTOCOL_V15.as_dict()["payload_high_mb"]
    )
    assert "0.5 s slots" in manifest["training_contract"]["configuration"]
    assert "all other settings remain V15 formal" in (
        manifest["training_contract"]["configuration"]
    )


@pytest.mark.parametrize("level", ["low", "medium"])
def test_low_and_medium_halfstep_scans_reuse_e2e_reference(
    tmp_path,
    level,
):
    jobs = runner.build_jobs(
        output_root=tmp_path,
        level=level,
        protocol_style="v15-formal-halfstep",
        device="cpu",
    )
    assert len(jobs) == 13
    assert "J8_L5" not in {job.profile_id for job in jobs}
    assert all(job.level == level for job in jobs)
    assert all(
        job.command[job.command.index("--total_steps") + 1] == "2000"
        for job in jobs
    )
    assert all(
        job.command[job.command.index("--data_level") + 1] == level
        for job in jobs
    )
    manifest = runner.build_manifest(jobs, device="cpu")
    assert manifest["data_level"] == level
    assert manifest["scan"]["new_training_points"] == 13
    assert manifest["default_reference"]["training_required"] is False
    assert "not retrained" in manifest["training_contract"][
        "baseline_reference"
    ]
    assert "V15 formal half-step" in manifest["training_contract"][
        "comparability_note"
    ]


def test_low_and_medium_formal_scans_keep_level_specific_orders(tmp_path):
    jobs = runner.build_jobs(
        output_root=tmp_path,
        level="low",
        protocol_style="v15-formal",
    )
    first = jobs[0]
    assert first.order == (1, 8, 6, 5, 3, 2, 7, 4)
    assert (
        first.command[first.command.index("--order") + 1]
        == "1,8,6,5,3,2,7,4"
    )
    assert first.command[first.command.index("--total_steps") + 1] == "10000"


def test_formal_config_matcher_accepts_expected_high_fields(tmp_path):
    job = runner.build_jobs(
        output_root=tmp_path,
        level="high",
        protocol_style="v15-formal",
        profile_ids=("J6_L5",),
    )[0]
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
    assert runner.inspect_existing_job(job) == {
        "status": "complete",
        "missing": [],
    }
