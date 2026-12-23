import json

import run_e5_navigation_gate as gate
from simulation_protocol import PROTOCOL


def _orders():
    return {
        pipeline_id: {
            "low": {
                "order": [1, 8, 6, 5, 2, 7, 3, 4],
                "meta": {},
            }
        }
        for pipeline_id in gate.GATE_PIPELINES
    }


def test_gate_builds_five_low_load_100_episode_jobs():
    jobs = gate.build_jobs(python="python3", orders=_orders())

    assert [job.pipeline_id for job in jobs] == list(gate.GATE_PIPELINES)
    for job in jobs:
        command = list(job.command)
        assert command[command.index("--data_level") + 1] == "low"
        assert command[command.index("--episodes") + 1] == "100"
        assert command[command.index("--eval_interval") + 1] == "5"
        assert command[command.index("--total_steps") + 1] == str(
            PROTOCOL.horizon_steps
        )
        assert "full-mission-gates-v1" in job.output.parts
        assert "e5-official-v12-b2-medium700-1000ep-v1" in job.output.parts


def test_gate_commands_preserve_blind_profiles():
    jobs = {
        job.pipeline_id: job
        for job in gate.build_jobs(python="python3", orders=_orders())
    }

    assert "--a2g_blind" in jobs["distance_tsp_ca_td3"].command
    assert "--a2g_blind" in jobs["eega_td3"].command
    assert "--a2g_blind" in jobs["sa_d3qn"].command


def test_gate_can_enable_boundary_projection_per_pipeline():
    jobs = gate.build_jobs(
        python="python3",
        orders=_orders(),
        boundary_safe_pipelines=gate.BOUNDARY_SAFE_PIPELINES,
        boundary_guard_margin_m=0.0,
    )
    by_pipeline = {job.pipeline_id: job for job in jobs}

    for pipeline_id in gate.BOUNDARY_SAFE_PIPELINES:
        command = list(by_pipeline[pipeline_id].command)
        assert "--boundary_heading_projection" in command
        assert (
            float(command[command.index("--boundary_guard_margin_m") + 1])
            == 0.0
        )
        assert by_pipeline[pipeline_id].boundary_heading_projection

    for pipeline_id in ("capud_g2a_tsp_ppo", "sa_d3qn"):
        command = list(by_pipeline[pipeline_id].command)
        assert "--boundary_heading_projection" not in command
        assert not by_pipeline[pipeline_id].boundary_heading_projection


def test_gate_can_enable_speed_aware_progress_for_ca_td3_only():
    jobs = gate.build_jobs(
        python="python3",
        orders=_orders(),
        speed_aware_progress_pipelines=(
            gate.SPEED_AWARE_PROGRESS_PIPELINES
        ),
        progress_speed_weight=1.0,
    )
    by_pipeline = {job.pipeline_id: job for job in jobs}

    for pipeline_id in gate.SPEED_AWARE_PROGRESS_PIPELINES:
        command = list(by_pipeline[pipeline_id].command)
        assert float(command[command.index("--progress_speed_weight") + 1]) == 1.0
        assert by_pipeline[pipeline_id].progress_speed_weight == 1.0

    for pipeline_id in ("eega_td3", "capud_g2a_tsp_ppo", "sa_d3qn"):
        command = list(by_pipeline[pipeline_id].command)
        assert "--progress_speed_weight" not in command
        assert by_pipeline[pipeline_id].progress_speed_weight == 0.0


def test_gate_classification_ignores_pretraining_episode_zero():
    history = [
        {"episode": 0, "visited_inspection_points": 8},
        {"episode": 5, "visited_inspection_points": 8},
        {"episode": 10, "visited_inspection_points": 8},
    ]
    assert gate.classify_gate(history) == {
        "gate_status": "pass",
        "max_visited": 8,
        "latest_visited": 8,
        "last_evaluated_episode": 10,
    }


def test_gate_classification_flags_failure_and_regression():
    assert gate.classify_gate(
        [
            {"episode": 5, "visited_inspection_points": 1},
            {"episode": 10, "visited_inspection_points": 1},
        ]
    )["gate_status"] == "fail"
    assert gate.classify_gate(
        [
            {"episode": 5, "visited_inspection_points": 8},
            {"episode": 10, "visited_inspection_points": 1},
        ]
    )["gate_status"] == "regressed"


def test_gate_rejects_pretraining_episode_as_eval_best(
    tmp_path, monkeypatch
):
    monkeypatch.setattr(gate, "GATE_ROOT", tmp_path / "gates")
    job = gate.build_jobs(python="python3", orders=_orders())[0]
    job.output.mkdir(parents=True)
    map_hashes = {"test": "hash"}
    monkeypatch.setattr(gate, "_protocol_map_hashes", lambda: map_hashes)
    monkeypatch.setattr(
        gate,
        "run_config_matches_profile",
        lambda config, profile: True,
    )
    (job.output / "run_config.json").write_text(
        json.dumps(
            {
                "protocol_version": PROTOCOL.version,
                "map_hashes": map_hashes,
                "episodes": gate.GATE_EPISODES,
            }
        ),
        encoding="utf-8",
    )
    (job.output / "eval_history.json").write_text(
        json.dumps(
            {
                "eval_best": {
                    "episode": 0,
                    "visited_inspection_points": 8,
                },
                "history": [{"episode": 0}],
            }
        ),
        encoding="utf-8",
    )

    result = gate.inspect_result(job, returncode=0, elapsed_s=1.0)

    assert result["gate_status"] == "invalid_online_selection"


def test_gate_loads_or_rebuilds_orders_for_custom_gate_root(
    tmp_path, monkeypatch
):
    gate_root = (tmp_path / "custom-gate").resolve()
    rebuilt_for = []

    def fake_solve_orders(output_root):
        rebuilt_for.append(output_root)
        return _orders()

    monkeypatch.setattr(gate, "solve_orders", fake_solve_orders)

    assert gate._load_orders(gate_root) == _orders()
    assert rebuilt_for == [gate_root]
