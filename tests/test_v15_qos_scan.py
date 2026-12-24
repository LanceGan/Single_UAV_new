import json
from dataclasses import asdict

from final_launch_profiles_v15 import DRM_HO_V15_PROFILE
from lookahead_ablation_profiles import (
    DATA_LEVELS,
    FROZEN_PRIGA_ORDERS,
)
from qos_scan import QOS_BUDGETS_S, schedule_for_qos
import run_v15_qos_scan as runner


def test_v15_qos_scan_builds_fifteen_1000_episode_jobs(tmp_path):
    jobs = runner.build_jobs(output_root=tmp_path)
    assert len(jobs) == 15
    assert {job.qos_budget_s for job in jobs} == set(QOS_BUDGETS_S)
    assert {job.level for job in jobs} == set(DATA_LEVELS)
    assert all(job.episodes == 1000 for job in jobs)
    assert all(job.eval_interval == 25 and job.seed == 1 for job in jobs)
    assert all(
        job.order == FROZEN_PRIGA_ORDERS[job.level] for job in jobs
    )

    for job in jobs:
        schedule = schedule_for_qos(job.qos_budget_s)
        assert job.scale == schedule.scale
        assert job.outage_risk_weight == schedule.outage_risk_weight
        assert job.qos_violation_penalty == schedule.qos_violation_penalty
        command = list(job.command)
        assert command[command.index("--episodes") + 1] == "1000"
        assert command[command.index("--variant") + 1] == "paper_lookahead"
        assert command[command.index("--map_neighborhood_steps") + 1] == "5"
        assert (
            command[command.index("--outage_max_s") + 1]
            == f"{job.qos_budget_s:g}"
        )
        assert float(
            command[command.index("--outage_risk_weight") + 1]
        ) == float(
            schedule.outage_risk_weight
        )
        assert "--allow_qos_budget_override" in command


def test_v15_qos_scan_manifest_uses_e5_default_for_q5(tmp_path):
    jobs = runner.build_jobs(output_root=tmp_path)
    manifest = runner.build_manifest(jobs, device="cpu")
    encoded = json.dumps(manifest)
    decoded = json.loads(encoded)
    assert decoded["episodes"] == 1000
    assert decoded["qos_budgets_s"] == [2.0, 4.0, 6.0, 8.0, 10.0]
    assert decoded["default_reference"]["qos_budget_s"] == 5.0
    assert decoded["default_reference"]["episodes"] == 3000
    assert len(decoded["jobs"]) == 15
    assert manifest["base_profile"]["name"] == DRM_HO_V15_PROFILE.name


def test_v15_qos_schedule_scales_guidance_and_completion_terms():
    q2 = schedule_for_qos(2.0)
    q10 = schedule_for_qos(10.0)
    assert q2.scale == 6.25
    assert q2.outage_risk_weight == 250.0
    assert q2.qos_violation_penalty == 6250.0
    assert q2.feasible_completion_reward == 12500.0
    assert q2.contiguous_outage_weight == 200.0
    assert q10.scale == 0.5
    assert q10.outage_risk_weight == 20.0
    assert q10.qos_violation_penalty == 500.0
    assert q10.feasible_completion_reward == 1000.0

    profile, schedule = runner._scheduled_profile(4.0)
    base = asdict(DRM_HO_V15_PROFILE)
    actual = asdict(profile)
    assert actual["outage_risk_weight"] == schedule.outage_risk_weight
    assert (
        actual["contiguous_outage_weight"]
        == schedule.contiguous_outage_weight
    )
    for key in (
        "state_dim",
        "variant",
        "map_neighborhood_steps",
        "progress_weight",
        "a2g_potential_weight",
        "a2g_upload_margin_weight",
        "upload_delay_weight",
        "upload_rate_weight",
        "heading_representation",
        "navigation_speed_floor_mps",
    ):
        assert actual[key] == base[key]
