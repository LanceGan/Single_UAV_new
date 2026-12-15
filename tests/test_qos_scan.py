from qos_scan import QOS_BUDGETS_S, schedule_for_qos
from run_drm_qos_scan import build_jobs


def test_qos_scan_schedule_is_centered_at_five_seconds():
    schedules = {value: schedule_for_qos(value) for value in (2, 4, 5, 6, 8, 10)}

    assert schedules[5].outage_risk_weight == 40
    assert schedules[5].contiguous_outage_weight == 200
    assert schedules[5].qos_violation_penalty == 1000
    assert schedules[5].feasible_completion_reward == 2000
    assert schedules[5].infeasible_completion_penalty == 2000
    assert [schedules[value].scale for value in (2, 4, 6, 8, 10)] == [
        6.25,
        1.5625,
        5 / 6,
        0.625,
        0.5,
    ]
    assert schedule_for_qos(2).outage_risk_weight == 250
    assert schedule_for_qos(2).qos_violation_penalty == 6250
    assert schedule_for_qos(2).feasible_completion_reward == 12500
    assert schedule_for_qos(10).outage_risk_weight == 20
    assert schedule_for_qos(10).qos_violation_penalty == 500
    assert schedule_for_qos(10).infeasible_completion_penalty == 1000


def test_scan_budget_set_excludes_standard_center():
    assert QOS_BUDGETS_S == (2, 4, 6, 8, 10)


def test_scan_builds_fifteen_commands_with_adaptive_terms(tmp_path):
    orders = {
        "drm_ho": {
            level: {"order": [1, 8, 6, 5, 3, 2, 7, 4]}
            for level in ("low", "medium", "high")
        }
    }
    jobs = build_jobs(
        orders=orders,
        output_root=tmp_path,
        python="python3",
    )

    assert len(jobs) == 15
    q2 = next(job for job in jobs if job.qos_budget_s == 2 and job.level == "low")
    command = list(q2.command)
    assert command[command.index("--episodes") + 1] == "1000"
    assert command[command.index("--eval_interval") + 1] == "25"
    assert command[command.index("--outage_max_s") + 1] == "2.0"
    assert command[command.index("--outage_risk_weight") + 1] == "250"
    assert command[command.index("--qos_violation_penalty") + 1] == "6250"
    assert command[command.index("--feasible_completion_reward") + 1] == "12500"
    assert command[command.index("--infeasible_completion_penalty") + 1] == "12500"
    assert command[command.index("--contiguous_outage_weight") + 1] == "200"
    assert command[command.index("--a2g_upload_margin_weight") + 1] == "100"
    assert command[command.index("--a2g_upload_slowdown_speed_mps") + 1] == "5"
    assert command[command.index("--heading_residual_limit_deg") + 1] == "30"
    assert "--boundary_heading_projection" not in command
    assert command[command.index("--progress_speed_weight") + 1] == "0.0"
    assert "--allow_qos_budget_override" in command


def test_strict_scan_can_be_limited_to_two_and_four_seconds(tmp_path):
    orders = {
        "drm_ho": {
            level: {"order": [1, 8, 6, 5, 3, 2, 7, 4]}
            for level in ("low", "medium", "high")
        }
    }
    jobs = build_jobs(
        orders=orders,
        output_root=tmp_path,
        python="python3",
        qos_budgets=(2, 4),
        episodes=300,
    )

    assert len(jobs) == 6
    q4 = next(job for job in jobs if job.qos_budget_s == 4 and job.level == "low")
    command = list(q4.command)
    assert command[command.index("--episodes") + 1] == "300"
    assert command[command.index("--outage_max_s") + 1] == "4.0"
    assert command[command.index("--outage_risk_weight") + 1] == "62.5"
