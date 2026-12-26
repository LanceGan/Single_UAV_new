import copy
import json
import math
from pathlib import Path

from evaluate_jl_lookahead_scan_formal import (
    DEFAULT_PROFILE_ID,
    _candidate_episodes,
    e2e_high_reference_report,
    e2e_reference_report,
    evaluate_profile,
    formal_eval_config,
)
from jl_lookahead_scan_profiles import get_profile
from simulation_protocol import PROTOCOL


def test_formal_candidate_episodes_follow_eval_interval():
    assert _candidate_episodes() == (25, 50, 75, 100)


def test_formal_eval_config_changes_only_evaluation_protocol_fields():
    source = {
        "protocol_version": "paper-final-v15-formal-halfstep-0p5s-2000step-v1",
        "protocol_mode": "final",
        "total_steps": 2000,
        "delta_t_s": 0.5,
        "dist_max": 0.1,
        "acceptance_radius_m": 10.0,
        "arrival_mode": "endpoint",
        "a2g_potential_weight": 5.0,
        "a2g_upload_margin_weight": 20.0,
        "upload_rate_weight": 5.0,
        "progress_weight": 4.0,
        "lookahead_enabled": True,
        "lookahead_directions": 6,
        "lookahead_samples": 7,
        "protocol": {"version": "training-halfstep"},
    }
    before = copy.deepcopy(source)
    patched = formal_eval_config(source)
    assert source == before
    assert patched["protocol_version"] == PROTOCOL.version
    assert patched["protocol"] == PROTOCOL.as_dict()
    assert patched["total_steps"] == 10000
    assert patched["delta_t_s"] == 0.1
    assert patched["dist_max"] == PROTOCOL.world_speed_max
    for key in (
        "protocol_mode",
        "acceptance_radius_m",
        "arrival_mode",
        "a2g_potential_weight",
        "a2g_upload_margin_weight",
        "upload_rate_weight",
        "progress_weight",
        "lookahead_enabled",
        "lookahead_directions",
        "lookahead_samples",
    ):
        assert patched[key] == before[key]


def test_j8_l5_reference_reuses_current_mixed_high_e2e():
    report = e2e_high_reference_report()
    assert report["source_kind"] == "current_v15_e2e_reference"
    assert report["lookahead_mode"] == "Lookahead-Off"
    assert report["mission_complete"] is True
    assert report["qos_feasible"] is True
    assert math.isclose(report["task_time_s"], 624.4)
    assert math.isclose(report["transmission_delay_s"], 369.9)
    assert math.isclose(
        report["max_contiguous_outage_s"],
        3.9303422721874504,
    )


def test_low_and_medium_reference_reports_use_lookahead_on_e2e():
    low = e2e_reference_report("low")
    assert low["lookahead_mode"] == "Lookahead-On"
    assert math.isclose(low["task_time_s"], 542.3)
    assert math.isclose(low["transmission_delay_s"], 108.6)
    assert math.isclose(
        low["max_contiguous_outage_s"],
        2.447276010517117,
    )
    medium = e2e_reference_report("medium")
    assert medium["lookahead_mode"] == "Lookahead-On"
    assert math.isclose(medium["task_time_s"], 653.6)
    assert math.isclose(medium["transmission_delay_s"], 257.8)
    assert math.isclose(
        medium["max_contiguous_outage_s"],
        4.172337203058755,
    )


def test_reference_only_profiles_write_metrics_without_training_actor(
    tmp_path,
):
    for level in ("low", "medium"):
        profile = get_profile(DEFAULT_PROFILE_ID, level=level)
        result = evaluate_profile(
            tmp_path / level,
            profile,
            _candidate_episodes(),
            level=level,
            eval_best_only=True,
        )
        assert result["source_kind"] == "current_v15_e2e_reference"
        assert result["lookahead_mode"] == "Lookahead-On"
        artifact = Path(result["artifact_dir"]) / "metrics.json"
        assert artifact.is_file()
        assert not (
            tmp_path
            / level
            / DEFAULT_PROFILE_ID
            / "paper_lookahead"
            / level
            / "td3_bc"
            / "models"
        ).exists()
