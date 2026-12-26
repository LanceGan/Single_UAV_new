"""Tests for the isolated V15-algorithm ICC-progress experiment."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from icc_exploration import sample_final_action_noise
from run_v15_icc_reward_curves import (
    ALGORITHMS,
    DRM_LOOKAHEAD_ON,
    SELECTABLE_ALGORITHMS,
    build_commands,
    build_parser,
)
from simulation_protocol import load_protocol
from simulation_protocol_v16_config import OVERRIDES, PROTOCOL_VERSION


ROOT = Path(__file__).resolve().parents[1]


def test_v16_protocol_restores_hybrid_kinematics():
    protocol = load_protocol(overrides=OVERRIDES)
    assert protocol.version == PROTOCOL_VERSION
    assert protocol.delta_t_s == pytest.approx(0.5)
    assert protocol.horizon_steps == 2_000
    assert protocol.mission_horizon_s == pytest.approx(1_000.0)
    assert protocol.speed_max_mps == pytest.approx(20.0)
    assert protocol.world_speed_max == pytest.approx(0.1)
    assert protocol.acceptance_radius_m == pytest.approx(20.0)
    assert protocol.arrival_mode == "segment"


def test_hybrid_commands_disable_guides_and_select_exploration():
    args = build_parser().parse_args([])
    commands = build_commands(args, Path("/tmp/v15-icc-test"))
    assert set(commands) == set(SELECTABLE_ALGORITHMS)
    for name, command in commands.items():
        assert "--teacher" in command
        assert command[command.index("--teacher") + 1] == "none"
        assert command[command.index("--acceptance_radius_m") + 1] == "20"
        assert command[command.index("--arrival_mode") + 1] == "segment"
        assert command[command.index("--eval_interval") + 1] == "25"
        if name in ("drm_ho", "eega_td3", "sa_d3qn"):
            assert command[command.index("--guide_prob") + 1] == "0"
            assert command[command.index("--bc_weight") + 1] == "0"
    assert (
        commands["drm_ho"][
            commands["drm_ho"].index("--exploration_strategy") + 1
        ]
        == "icc_adaptive"
    )
    assert (
        commands["sa_d3qn"][
            commands["sa_d3qn"].index("--epsilon_schedule") + 1
        ]
        == "episode"
    )
    assert (
        commands["capud_ppo"][
            commands["capud_ppo"].index("--capud_exploration_mode") + 1
        ]
        == "policy_std"
    )
    for option in (
        "--a2g_potential_weight",
        "--a2g_upload_margin_weight",
        "--upload_rate_weight",
    ):
        values = {
            command[command.index(option) + 1]
            for command in commands.values()
        }
        assert values == {"0"}
    for name in ("eega_td3", "sa_d3qn"):
        command = commands[name]
        assert (
            command[command.index("--reward_profile") + 1]
            == "icc_stabilized"
        )
    for name in ("drm_ho", DRM_LOOKAHEAD_ON, "capud_ppo"):
        assert "--reward_profile" not in commands[name]
    assert (
        build_parser().parse_args(["--algorithm", "baselines"]).algorithm
        == "baselines"
    )
    assert (
        build_parser()
        .parse_args(["--algorithm", "stabilized_baselines"])
        .algorithm
        == "stabilized_baselines"
    )
    assert (
        "--lookahead_enabled" in commands[DRM_LOOKAHEAD_ON]
        and "--disable_lookahead"
        not in commands[DRM_LOOKAHEAD_ON]
        and "--disable_lookahead" in commands["drm_ho"]
    )


def test_icc_final_action_noise_uses_normalized_speed_and_heading_scale():
    noise_a = sample_final_action_noise(
        0.25,
        max_speed_mps=20.0,
        rng=np.random.default_rng(11),
    )
    noise_b = sample_final_action_noise(
        0.5,
        max_speed_mps=20.0,
        rng=np.random.default_rng(11),
    )
    np.testing.assert_allclose(noise_b, 2.0 * noise_a)
    assert abs(noise_a[0]) <= 0.25 * 20.0 * 5.0
    assert abs(noise_a[1]) <= 0.25 * 5.0


def test_v16_world_replaces_only_progress_with_icc_positive_meters():
    script = r"""
import json, math
import numpy as np
from simulation_protocol import PROTOCOL
from World import World

order = [1, 8, 6, 5, 4, 7, 2, 3]
world = World(
    length=PROTOCOL.world_length,
    width=PROTOCOL.world_length,
    uav_num=1,
    dist_max=PROTOCOL.world_speed_max,
    delta_t=PROTOCOL.delta_t_s,
    t=PROTOCOL.horizon_steps,
    uav_h=1.0,
    data_size=300,
    data_sizes=PROTOCOL.payloads("medium"),
    outage_max_s=5.0,
    state_outage_max_s=5.0,
    ini_loc=PROTOCOL.start_world,
    end_loc=PROTOCOL.end_world,
    users_name="results/datas/Users_8.txt",
    BS_loc=PROTOCOL.gbs_world,
    traverse_sequence=order,
    variant="paper_lookahead",
    map_neighborhood_steps=5,
    lookahead_enabled=False,
    a2g_blind=False,
    qos_enforcement="continue",
    bandwidth_mhz=PROTOCOL.bandwidth_mhz,
    protocol_mode="final",
    acceptance_radius_override_m=20.0,
    arrival_mode="segment",
)
state, t = world.reset()
target = np.asarray(world.target_loc) - np.asarray(
    [world.UAVs[0].x, world.UAVs[0].y]
)
heading = math.atan2(target[1], target[0])
world.step_inside([20.0, heading], state, t)
print(json.dumps({
    "protocol": world.final_protocol.version,
    "progress_schema": world.progress_schema,
    "progress_term": world.reward_summary()["progress"],
    "delta_t": world.delta_T,
    "dist_max": world.dist_max,
    "a2g_reward_aware": world.reward_a2g_aware,
}))
"""
    env = os.environ.copy()
    env["SIMULATION_PROTOCOL_VERSION"] = "v16"
    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=ROOT,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    report = json.loads(completed.stdout.strip().splitlines()[-1])
    assert report["protocol"] == PROTOCOL_VERSION
    assert report["progress_schema"] == "icc_positive_net_progress_m_v1"
    assert report["progress_term"] == pytest.approx(0.1)
    assert report["delta_t"] == pytest.approx(0.5)
    assert report["dist_max"] == pytest.approx(0.1)
    assert report["a2g_reward_aware"] is False
