import json

import summarize_e5_short_run as summary
from simulation_protocol import PROTOCOL


def _result(job_id, **overrides):
    pipeline_id, level = job_id.split("/", 1)
    payload = sum(PROTOCOL.payloads(level))
    result = {
        "job_id": job_id,
        "pipeline_id": pipeline_id,
        "level": level,
        "returncode": 0,
        "gate_status": "pass",
        "last_evaluated_episode": 100,
        "max_visited": 8,
        "latest_visited": 8,
        "eval_best_episode": 25,
        "eval_best_mission_complete": True,
        "eval_best_qos_feasible": False,
        "eval_best_visited": 8,
        "eval_best_uploaded_mb": float(payload),
        "eval_best_task_time_s": 500.0,
        "eval_best_transmission_delay_s": 25.0,
        "eval_best_max_contiguous_outage_s": 6.0,
        "eval_best_checkpoint_present": True,
        "output": f"/tmp/{job_id}",
    }
    result.update(overrides)
    return result


def _write(path, results):
    path.write_text(
        json.dumps(
            {
                "protocol_version": PROTOCOL.version,
                "launch_profile_version": (
                    "e5-official-v11-drm-guided-no-lookahead"
                ),
                "results": results,
            }
        ),
        encoding="utf-8",
    )
    return path


def test_short_run_audit_marks_all_five_by_three_ready(tmp_path):
    first = _write(
        tmp_path / "first.json",
        [_result(job_id) for job_id in summary.EXPECTED_JOBS[::2]],
    )
    second = _write(
        tmp_path / "second.json",
        [_result(job_id) for job_id in summary.EXPECTED_JOBS[1::2]],
    )

    result = summary.build_summary((first, second))

    assert result["formal_training_ready"] is True
    assert result["present_jobs"] == 15
    assert all(
        item["full_mission_demonstrated"]
        for item in result["pipeline_audit"].values()
    )


def test_short_run_audit_rejects_missing_or_invalid_job(tmp_path):
    results = [_result(job_id) for job_id in summary.EXPECTED_JOBS]
    results[-1] = _result(
        summary.EXPECTED_JOBS[-1],
        gate_status="failed_process",
        returncode=1,
    )
    source = _write(tmp_path / "gate.json", results)

    result = summary.build_summary((source,))

    assert result["formal_training_ready"] is False
    assert result["criteria"]["all_15_runs_complete"] is False
    assert result["criteria"]["all_outputs_valid"] is False


def test_incomplete_timeout_does_not_become_a_completed_objective(tmp_path):
    results = [_result(job_id) for job_id in summary.EXPECTED_JOBS]
    results[0] = _result(
        summary.EXPECTED_JOBS[0],
        eval_best_mission_complete=False,
        eval_best_visited=0,
        eval_best_uploaded_mb=0.0,
        eval_best_task_time_s=PROTOCOL.mission_horizon_s,
        eval_best_transmission_delay_s=0.0,
    )
    source = _write(tmp_path / "gate.json", results)

    result = summary.build_summary((source,))

    record = result["records"][0]
    assert record["navigation_complete"] is False
    assert record["eval_best_objective_s"] is None
