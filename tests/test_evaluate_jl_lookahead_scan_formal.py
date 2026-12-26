import copy
import json
from pathlib import Path

from evaluate_jl_lookahead_scan_formal import (
    _candidate_episodes,
    formal_eval_config,
)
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
