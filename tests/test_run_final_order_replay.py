import json
from pathlib import Path

import numpy as np
import pytest
import torch

import run_final_order_replay as replay
from simulation_protocol import PROTOCOL


def test_final_e2_matrix_has_eighteen_jobs(monkeypatch, tmp_path):
    orders = {
        pipeline: {
            level: {"order": list(range(1, 9))}
            for level in replay.LEVELS
        }
        for pipeline in (
            "drm_ho",
            "eega_td3",
            "drl_sa",
            "sa_d3qn",
            "mco_astar_eeap_pso",
        )
    }
    monkeypatch.setattr(replay, "_orders", lambda: orders)
    monkeypatch.setattr(
        replay.final_sequences,
        "yang_final",
        lambda level, seed: (list(range(1, 9)), {}),
    )

    jobs = replay.build_jobs(
        output_root=tmp_path / "E2",
        actor_root=tmp_path / "E1",
    )

    assert len(jobs) == 18
    assert {job.level for job in jobs} == set(replay.LEVELS)
    assert {job.method for job in jobs} == set(replay.METHODS)


def test_actor_checkpoint_paths_are_final_eval_best(tmp_path):
    run = replay._actor_run_dir(tmp_path / "ca_td3", "low")
    checkpoint = replay._actor_checkpoint(run)

    assert run.name == "td3_bc"
    assert checkpoint.name == "td3_bc_td3_actoreval_best.pth"


def test_complete_requires_assisted_protocol_and_actor_hash(
    monkeypatch, tmp_path
):
    actor = tmp_path / "actor.pth"
    actor.write_bytes(b"actor")
    actor_run = tmp_path / "actor_run"
    actor_run.mkdir()
    (actor_run / "run_config.json").write_text("{}", encoding="utf-8")
    output = tmp_path / "E2" / "priga" / "low"
    output.mkdir(parents=True)
    order = list(range(1, 9))
    config = {
        "protocol_version": PROTOCOL.version,
        "protocol_mode": "final",
        "level": "low",
        "method": "priga",
        "inspection_order": order,
        "training_episodes": 0,
        "total_steps": PROTOCOL.horizon_steps,
        "actor_sha256": replay._sha256(actor),
        "actor_config_sha256": replay._sha256(actor_run / "run_config.json"),
        "map_hashes": replay._map_hashes(),
    }
    config["config_sha256"] = replay._config_sha256(config)
    metrics = {
        "actor_assisted": True,
        "run_config_sha256": config["config_sha256"],
        "method": replay.DISPLAY_NAMES["priga"],
        "inspection_order": order,
    }
    (output / "run_config.json").write_text(json.dumps(config))
    (output / "metrics.json").write_text(json.dumps(metrics))
    for name in ("eval_history.json", "training_history.npz", "trajectory.npz"):
        (output / name).write_bytes(b"x")
    job = replay.ReplayJob(
        "E2/priga/low",
        "low",
        "priga",
        replay.DISPLAY_NAMES["priga"],
        tuple(order),
        output,
        actor_run,
        actor,
    )

    assert replay._complete(job)
    actor.write_bytes(b"changed")
    assert not replay._complete(job)


def test_actor_controller_takes_over_after_no_progress(monkeypatch):
    class UAV:
        x = 0.0
        y = 0.0

    class World:
        t = 0
        Traverse_order = 0
        target_dis = 1.0
        UAVs = [UAV()]

    class Actor:
        def __call__(self, state):
            return torch.tensor([[20.0, 0.0]])

    class Guide:
        def action(self):
            return np.asarray([10.0, 0.0])

    monkeypatch.setattr(
        replay,
        "MapGuide",
        lambda world, use_a2g=True: Guide(),
    )
    controller = replay.ActorMapGuideController(
        World(), Actor(), stall_slots=2
    )
    first = controller(np.zeros(8, dtype=np.float32))
    controller.world.t = 2
    second = controller(np.zeros(8, dtype=np.float32))

    np.testing.assert_allclose(first, [20.0, 0.0])
    assert controller.takeover_step == 2
    assert controller.actor_steps == 1
    assert controller.mapguide_steps == 1
    assert second.shape == (2,)
