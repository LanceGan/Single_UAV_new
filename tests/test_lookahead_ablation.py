import json
from dataclasses import asdict

import numpy as np

from benchmark_lookahead_runtime import (
    benchmark_all,
    benchmark_profile,
    make_fixed_positions,
    write_runtime_outputs,
)
from final_launch_profiles_v15 import DRM_HO_V15_PROFILE
from lookahead_ablation_profiles import (
    DATA_LEVELS,
    EXPECTED_PAYLOADS_MB,
    FORMAL_EPISODES,
    FROZEN_PRIGA_ORDERS,
    FROZEN_PRIGA_MEDIUM_ORDER,
    LOOKAHEAD_PROFILES,
    SENSITIVITY_EPISODES,
    TRAINING_EXPERIMENT_IDS,
    get_lookahead_profile,
    run_config_matches_profile,
)
import run_lookahead_ablation as runner
from simulation_protocol_v15 import PROTOCOL_V15


def _strip_launch_overrides(command):
    result = list(command)
    for flag in (
        "--lookahead_enabled",
        "--disable_lookahead",
    ):
        result = [token for token in result if token != flag]
    for flag in (
        "--map_neighborhood_steps",
        "--lookahead_directions",
        "--lookahead_samples",
        "--output_root",
    ):
        while flag in result:
            index = result.index(flag)
            del result[index : index + 2]
    return result


def _run_config_for(job):
    config = asdict(DRM_HO_V15_PROFILE)
    config.update(
        {
            "protocol_mode": "final",
            "protocol_version": PROTOCOL_V15.version,
            "data_level": job.level,
            "episodes": job.episodes,
            "eval_interval": job.eval_interval,
            "seed": job.seed,
            "order": list(job.order),
            "payloads_mb": PROTOCOL_V15.payloads(job.level).tolist(),
            "map_neighborhood_steps": job.map_neighborhood_steps,
            "lookahead_enabled": job.lookahead_enabled,
            "lookahead_directions": job.lookahead_directions,
            "lookahead_samples": job.lookahead_samples,
            "state_dim": 12,
            "map_hashes": runner._protocol_map_hashes(),
            "preflight_success": True,
        }
    )
    return config


def test_lookahead_profiles_match_confirmed_matrix():
    for level in DATA_LEVELS:
        assert (
            tuple(float(value) for value in PROTOCOL_V15.payloads(level))
            == EXPECTED_PAYLOADS_MB[level]
        )
    assert FROZEN_PRIGA_ORDERS["low"] == (1, 8, 6, 5, 3, 2, 7, 4)
    assert FROZEN_PRIGA_MEDIUM_ORDER == (1, 8, 6, 5, 4, 7, 2, 3)
    assert FROZEN_PRIGA_ORDERS["high"] == (1, 8, 6, 5, 4, 7, 2, 3)
    observed = {
        profile.experiment_id: (
            profile.lookahead_enabled,
            profile.lookahead_directions,
            profile.lookahead_samples,
        )
        for profile in LOOKAHEAD_PROFILES
    }
    assert observed == {
        "E1": (False, None, None),
        "E2": (True, 4, 5),
        "E3": (True, 8, 5),
        "E4": (True, 16, 5),
        "E5": (True, 32, 5),
        "E6": (True, 8, 1),
        "E7": (True, 8, 3),
        "E8": (True, 8, 10),
        "E9": (True, 8, 20),
    }
    assert get_lookahead_profile("E9").max_samples == 160
    assert get_lookahead_profile("E9").lookahead_distance_m == 40.0
    assert get_lookahead_profile("E1").max_samples is None
    assert get_lookahead_profile("E1").data_levels == DATA_LEVELS
    assert get_lookahead_profile("E1").training_episodes == FORMAL_EPISODES
    assert get_lookahead_profile("E1").training_required is True
    assert get_lookahead_profile("E3").data_levels == DATA_LEVELS
    assert get_lookahead_profile("E3").training_episodes is None
    assert get_lookahead_profile("E3").training_required is False
    for experiment_id in ("E2", "E4", "E5", "E6", "E7", "E8", "E9"):
        assert (
            get_lookahead_profile(experiment_id).training_episodes
            == SENSITIVITY_EPISODES
        )
    assert TRAINING_EXPERIMENT_IDS == (
        "E1",
        "E2",
        "E4",
        "E5",
        "E6",
        "E7",
        "E8",
        "E9",
    )


def test_build_jobs_changes_only_lookahead_controls(tmp_path):
    jobs = runner.build_jobs(
        output_root=tmp_path,
        experiment_ids=("E1", "E2", "E6", "E9"),
        episodes=100,
    )
    by_id = {job.job_id: job for job in jobs}
    assert [job.job_id for job in jobs] == [
        "E1-low",
        "E1-medium",
        "E1-high",
        "E2-medium",
        "E6-medium",
        "E9-medium",
    ]
    assert all(job.seed == 1 for job in jobs)
    assert all(job.order == FROZEN_PRIGA_ORDERS[job.level] for job in jobs)
    assert all(job.episodes == 100 and job.eval_interval == 25 for job in jobs)
    assert all(
        job.level == "medium"
        for job in jobs
        if job.experiment_id != "E1"
    )

    normalized = {
        job.job_id: _strip_launch_overrides(job.command)
        for job in jobs
    }
    assert normalized["E1-medium"] == normalized["E2-medium"]
    assert normalized["E2-medium"] == normalized["E6-medium"]
    assert normalized["E6-medium"] == normalized["E9-medium"]
    assert "--boundary_heading_projection" not in normalized["E2-medium"]
    assert "--progress_speed_weight" not in normalized["E2-medium"]

    off_command = list(by_id["E1-medium"].command)
    assert "--disable_lookahead" in off_command
    assert "--lookahead_enabled" not in off_command
    assert "--lookahead_directions" not in off_command
    assert "--lookahead_samples" not in off_command

    j4_command = list(by_id["E2-medium"].command)
    assert j4_command[j4_command.index("--lookahead_directions") + 1] == "4"
    assert j4_command[j4_command.index("--lookahead_samples") + 1] == "5"
    assert j4_command[j4_command.index("--map_neighborhood_steps") + 1] == "5"

    long_command = list(by_id["E9-medium"].command)
    assert long_command[long_command.index("--lookahead_samples") + 1] == "20"
    assert long_command[long_command.index("--map_neighborhood_steps") + 1] == "20"

    for level in DATA_LEVELS:
        command = list(by_id[f"E1-{level}"].command)
        assert command[command.index("--data_level") + 1] == level
        assert (
            command[command.index("--order") + 1]
            == ",".join(
                str(node) for node in FROZEN_PRIGA_ORDERS[level]
            )
        )


def test_e3_default_reference_is_not_a_training_job(tmp_path):
    try:
        runner.build_jobs(
            output_root=tmp_path,
            experiment_ids=("E3",),
            episodes=100,
        )
    except ValueError as error:
        assert "reference-only" in str(error)
    else:
        raise AssertionError("E3 must not be launched as a training arm")


def test_default_episode_budgets_match_ablation_and_sensitivity_scope(
    tmp_path,
):
    jobs = runner.build_jobs(
        output_root=tmp_path,
        experiment_ids=("E1", "E2", "E9"),
    )
    episodes = {job.job_id: job.episodes for job in jobs}
    assert episodes == {
        "E1-low": FORMAL_EPISODES,
        "E1-medium": FORMAL_EPISODES,
        "E1-high": FORMAL_EPISODES,
        "E2-medium": SENSITIVITY_EPISODES,
        "E9-medium": SENSITIVITY_EPISODES,
    }


def test_manifest_records_12d_action_and_shared_contract(tmp_path):
    jobs = runner.build_jobs(output_root=tmp_path)
    manifest = runner.build_manifest(jobs, device="cpu")
    encoded = json.dumps(manifest)
    assert json.loads(encoded)["state_dim"] == 12
    assert manifest["action_dim"] == 2
    assert manifest["seed"] == 1
    assert manifest["ablation_data_levels"] == list(DATA_LEVELS)
    assert manifest["parameter_sweep_data_level"] == "medium"
    assert manifest["inspection_orders_by_level"] == {
        level: list(FROZEN_PRIGA_ORDERS[level])
        for level in DATA_LEVELS
    }
    assert manifest["payloads_mb_by_level"] == {
        level: list(EXPECTED_PAYLOADS_MB[level])
        for level in DATA_LEVELS
    }
    assert len(manifest["jobs"]) == 10
    assert manifest["training_contract"]["training_configuration_count"] == 8
    assert manifest["training_contract"]["training_instances"] == 10
    assert manifest["episodes_by_configuration"] == {
        "E1": FORMAL_EPISODES,
        "E2": SENSITIVITY_EPISODES,
        "E4": SENSITIVITY_EPISODES,
        "E5": SENSITIVITY_EPISODES,
        "E6": SENSITIVITY_EPISODES,
        "E7": SENSITIVITY_EPISODES,
        "E8": SENSITIVITY_EPISODES,
        "E9": SENSITIVITY_EPISODES,
    }
    assert [job.job_id for job in jobs] == [
        "E1-low",
        "E1-medium",
        "E1-high",
        "E2-medium",
        "E4-medium",
        "E5-medium",
        "E6-medium",
        "E7-medium",
        "E8-medium",
        "E9-medium",
    ]
    assert [
        profile["experiment_id"]
        for profile in manifest["reference_profiles"]
    ] == ["E3"]
    assert manifest["reference_profiles"][0]["training_required"] is False
    assert set(manifest["map_hashes"]) == {
        "RadioMap_G2A.npz",
        "RadioMap_A2G.npz",
    }


def test_lookahead_profile_matcher_accepts_exact_off_and_l_sweep(tmp_path):
    jobs = runner.build_jobs(
        output_root=tmp_path,
        experiment_ids=("E1", "E6"),
        episodes=100,
    )
    for job in jobs:
        config = _run_config_for(job)
        profile = get_lookahead_profile(job.experiment_id)
        assert run_config_matches_profile(config, profile)

    e6_job = next(job for job in jobs if job.experiment_id == "E6")
    config = _run_config_for(e6_job)
    config["lookahead_samples"] = 3
    config["map_neighborhood_steps"] = 3
    assert not run_config_matches_profile(
        config,
        get_lookahead_profile("E6"),
    )


def test_inspect_existing_job_recognizes_only_complete_matching_runs(
    tmp_path,
):
    job = next(
        item
        for item in runner.build_jobs(
            output_root=tmp_path,
            experiment_ids=("E1",),
            episodes=100,
        )
        if item.job_id == "E1-medium"
    )
    assert runner.inspect_existing_job(job)["status"] == "missing"
    job.run_dir.mkdir(parents=True)
    (job.run_dir / "run_config.json").write_text(
        json.dumps(_run_config_for(job)),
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
    np.savez(job.run_dir / "training_history.npz", episode_rewards=[0.0])
    checkpoint = (
        job.run_dir
        / "models"
        / "td3_bc_td3_actoreval_best.pth"
    )
    checkpoint.parent.mkdir(parents=True)
    checkpoint.write_bytes(b"test")

    assert runner.inspect_existing_job(job) == {
        "status": "complete",
        "missing": [],
    }


def test_runtime_benchmark_uses_shared_positions_and_marks_off_na(tmp_path):
    positions = make_fixed_positions(10)
    np.testing.assert_array_equal(positions, make_fixed_positions(10))
    assert positions.shape == (10, 2)

    off = benchmark_profile(
        get_lookahead_profile("E1"),
        positions=positions[:2],
        warmup=0,
    )
    enabled = benchmark_profile(
        get_lookahead_profile("E2"),
        positions=positions[:2],
        warmup=0,
    )
    assert off["runtime_ms_mean"] is None
    assert off["runtime_ms_p95"] is None
    assert off["map_query_calls"] == 0
    assert off["valid_directions_mean"] == 0.0
    assert enabled["runtime_ms_mean"] >= 0.0
    assert enabled["runtime_ms_p95"] >= enabled["runtime_ms_mean"]
    assert enabled["map_query_calls"] > 0
    assert enabled["timed_observations"] == 2

    payload = benchmark_all(
        positions=positions[:2],
        warmup=0,
        profiles=[get_lookahead_profile("E1")],
    )
    write_runtime_outputs(payload, tmp_path)
    csv_text = (
        tmp_path / "lookahead_runtime_metrics.csv"
    ).read_text(encoding="utf-8")
    assert "N.A." in csv_text
    assert "—" in csv_text
    assert json.loads(
        (tmp_path / "lookahead_runtime_metrics.json").read_text(
            encoding="utf-8"
        )
    )["rows"][0]["lookahead_enabled"] is False
