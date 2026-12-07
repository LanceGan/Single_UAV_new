"""Replay final E2 CA-TD3 actors on the inspection-order grid."""

from __future__ import annotations

import argparse
import concurrent.futures
import contextlib
import hashlib
import io
import json
import os
import subprocess
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import torch

import final_sequences
from final_launch_profiles import PROFILE_VERSION
from evaluate_policy import (
    _build_world,
    load_actor,
    load_run_context,
    rollout,
)
from map_guidance import MapGuide
from mission_preflight import run_preflight
from run_final_e5 import (
    ORDER_CACHE_SCHEMA,
    acquire_output_lock,
    order_source_fingerprint,
    release_output_lock,
)
from simulation_protocol import PROTOCOL


ROOT = Path(__file__).resolve().parent
ORDERS_PATH = (
    ROOT / "journal_results" / "e5-official-v12-common-guidance" / "orders.json"
)
LEVELS = ("low", "medium", "high")
METHODS = (
    "priga",
    "yang_style",
    "eega",
    "drl_sa",
    "sa_d3qn",
    "eeap_pso",
)
DISPLAY_NAMES = {
    "priga": "Proposed PRIGA",
    "yang_style": "Yang-style",
    "eega": "EEGA",
    "drl_sa": "DRL-SA / G2A-aware SA",
    "sa_d3qn": "SA-D3QN / distance-only SA",
    "eeap_pso": "EEAP-PSO",
}


@dataclass(frozen=True)
class ReplayJob:
    job_id: str
    level: str
    method: str
    display_name: str
    order: tuple[int, ...]
    output_dir: Path
    actor_run_dir: Path
    actor_checkpoint: Path


def _sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _config_sha256(config: dict) -> str:
    payload = {
        key: value for key, value in config.items()
        if key != "config_sha256"
    }
    return hashlib.sha256(
        json.dumps(
            payload, sort_keys=True, separators=(",", ":")
        ).encode("utf-8")
    ).hexdigest()


def _map_hashes() -> dict[str, str]:
    directory = Path(PROTOCOL.map_directory)
    return {
        name: _sha256(directory / name)
        for name in ("RadioMap_G2A.npz", "RadioMap_A2G.npz")
    }


def _orders() -> dict:
    payload = json.loads(ORDERS_PATH.read_text(encoding="utf-8"))
    if payload.get("protocol_version") != PROTOCOL.version:
        raise ValueError("cached order protocol is stale")
    if payload.get("launch_profile_version") != PROFILE_VERSION:
        raise ValueError("cached order launch profile is stale")
    if payload.get("cache_schema") != ORDER_CACHE_SCHEMA:
        raise ValueError("cached order schema is stale")
    if payload.get("source_fingerprint") != order_source_fingerprint():
        raise ValueError("cached order source fingerprint is stale")
    return payload["orders"]


def _method_order(method: str, level: str, orders: dict) -> list[int]:
    if method == "yang_style":
        order, _ = final_sequences.yang_final(
            level, seed=PROTOCOL.training_seed
        )
        return [int(node) for node in order]
    if method == "drl_sa":
        order, _ = final_sequences.sa_g2a_final(
            level, seed=PROTOCOL.training_seed
        )
        return [int(node) for node in order]
    pipeline = {
        "priga": "drm_ho",
        "eega": "eega_td3",
        "sa_d3qn": "sa_d3qn",
        "eeap_pso": "mco_astar_eeap_pso",
    }[method]
    return [int(node) for node in orders[pipeline][level]["order"]]


def _actor_run_dir(actor_root: Path, level: str) -> Path:
    return actor_root.resolve() / "baseline" / level / "td3_bc"


def _actor_checkpoint(run_dir: Path) -> Path:
    return run_dir / "models" / "td3_bc_td3_actoreval_best.pth"


def build_jobs(
    *,
    output_root: Path,
    actor_root: Path,
    levels=LEVELS,
    methods=METHODS,
) -> list[ReplayJob]:
    output_root = output_root.resolve()
    actor_root = actor_root.resolve()
    orders = _orders()
    jobs = []
    for level in levels:
        actor_run = _actor_run_dir(actor_root, level)
        checkpoint = _actor_checkpoint(actor_run)
        for method in methods:
            order = _method_order(method, level, orders)
            if sorted(order) != list(range(1, 9)):
                raise ValueError(f"{method}/{level} is not a legal 8-point order")
            jobs.append(
                ReplayJob(
                    job_id=f"E2/{method}/{level}",
                    level=level,
                    method=method,
                    display_name=DISPLAY_NAMES[method],
                    order=tuple(order),
                    output_dir=output_root / method / level,
                    actor_run_dir=actor_run,
                    actor_checkpoint=checkpoint,
                )
            )
    return jobs


def _validate_actor_run(job: ReplayJob):
    if not job.actor_checkpoint.is_file():
        raise FileNotFoundError(
            f"final CA-TD3 eval_best actor not found: {job.actor_checkpoint}"
        )
    context = load_run_context(
        job.actor_run_dir,
        delta_t=PROTOCOL.delta_t_s,
        policy_interval_s=PROTOCOL.delta_t_s,
        bandwidth_mhz=PROTOCOL.bandwidth_mhz,
    )
    if context.protocol_mode != "final":
        raise ValueError("E2 requires an official final-protocol actor")
    if context.algorithm != "td3_bc":
        raise ValueError("E2 requires a CA-TD3 (`td3_bc`) actor")
    expected_order = tuple(_method_order("priga", job.level, _orders()))
    if tuple(context.order) != expected_order:
        raise ValueError(
            f"actor order for {job.level} is not the frozen PRIGA order"
        )
    return context


def _replay_context(actor_context, job: ReplayJob):
    config = dict(actor_context.config)
    config.update(
        {
            "algorithm": "td3_bc",
            "data_level": job.level,
            "episodes": 0,
            "training_episodes": 0,
            "replay_episodes": 1,
            "order": list(job.order),
            "sequence_method": job.display_name,
            "evaluation_control": (
                "E1 CA-TD3 eval_best actor followed by logged MapGuide "
                "takeover after stagnation"
            ),
        }
    )
    return replace(
        actor_context,
        run_dir=job.output_dir,
        config=config,
        order=job.order,
    )


class ActorMapGuideController:
    """Run the actor until it stalls, then keep MapGuide active for the mission."""

    def __init__(self, world, actor, *, stall_slots):
        self.world = world
        self.actor = actor
        self.guide = MapGuide(world, use_a2g=True)
        self.stall_slots = int(stall_slots)
        self.last_target = int(world.Traverse_order)
        self.best_distance = float(world.target_dis)
        self.last_progress_step = 0
        self.takeover_step = None
        self.actor_steps = 0
        self.mapguide_steps = 0

    def __call__(self, state):
        now = int(self.world.t)
        target = int(self.world.Traverse_order)
        distance = float(self.world.target_dis)
        if (
            target != self.last_target
            or distance < self.best_distance - 1e-6
        ):
            self.last_target = target
            self.best_distance = distance
            self.last_progress_step = now
        elif (
            self.takeover_step is None
            and now - self.last_progress_step >= self.stall_slots
        ):
            self.takeover_step = now

        if self.takeover_step is None:
            self.actor_steps += 1
            with torch.no_grad():
                return self.actor(
                    torch.as_tensor(
                        state, dtype=torch.float32
                    ).unsqueeze(0)
                )[0].numpy()
        self.mapguide_steps += 1
        return self.guide.action()


def _complete(job: ReplayJob) -> bool:
    required = (
        "run_config.json",
        "metrics.json",
        "eval_history.json",
        "training_history.npz",
        "trajectory.npz",
    )
    if not all((job.output_dir / name).is_file() for name in required):
        return False
    actor_config_path = job.actor_run_dir / "run_config.json"
    if not job.actor_checkpoint.is_file() or not actor_config_path.is_file():
        return False
    try:
        config = json.loads(
            (job.output_dir / "run_config.json").read_text(encoding="utf-8")
        )
        metrics = json.loads(
            (job.output_dir / "metrics.json").read_text(encoding="utf-8")
        )
    except (OSError, ValueError, json.JSONDecodeError):
        return False
    return bool(
        config.get("protocol_version") == PROTOCOL.version
        and config.get("protocol_mode") == "final"
        and config.get("level") == job.level
        and config.get("method") == job.method
        and config.get("inspection_order") == list(job.order)
        and int(config.get("training_episodes", -1)) == 0
        and int(config.get("total_steps", -1)) == PROTOCOL.horizon_steps
        and config.get("actor_sha256") == _sha256(job.actor_checkpoint)
        and config.get("actor_config_sha256") == _sha256(actor_config_path)
        and config.get("config_sha256") == _config_sha256(config)
        and config.get("map_hashes") == _map_hashes()
        and metrics.get("actor_assisted") is True
        and metrics.get("run_config_sha256") == config.get("config_sha256")
        and metrics.get("method") == job.display_name
        and metrics.get("inspection_order") == list(job.order)
    )


def _fallback_report(job, run_dir):
    fallback = run_preflight(
        job.level,
        output_dir=run_dir / "mapguide_fallback",
        order=job.order,
        outage_max_s=PROTOCOL.outage_budget_s,
        total_steps=PROTOCOL.horizon_steps,
        a2g_blind=False,
        outage_probability_threshold=PROTOCOL.outage_probability_threshold,
        qos_enforcement="continue",
        protocol_mode="final",
    )
    fallback.update(
        {
            "task_time_s": float(fallback.pop("time_s")),
            "outage_time_s": float(fallback.pop("outage_s")),
            "total_outage_time_s": float(fallback.pop("total_outage_s")),
            "visited_inspection_points": int(fallback.pop("visited_points")),
            "expected_inspection_points": len(job.order),
            "mapguide_fallback_trace": str(
                run_dir
                / "mapguide_fallback"
                / job.level
                / "preflight_trace.npz"
            ),
        }
    )
    return fallback


def execute(job: ReplayJob, *, stall_slots: int) -> dict:
    torch.set_num_threads(1)
    actor_context = _validate_actor_run(job)
    context = _replay_context(actor_context, job)
    actor = load_actor(
        job.actor_checkpoint,
        context.state_dim,
        context.net_width,
        algorithm="td3_bc",
        max_distance=context.dist_max,
        max_action_value=context.max_speed_mps,
        final_action_order=True,
        heading_representation=context.heading_representation,
        heading_residual_limit_rad=context.heading_residual_limit_rad,
        navigation_speed_floor_mps=context.navigation_speed_floor_mps,
        navigation_goal_radius_m=context.navigation_goal_radius_m,
        boundary_heading_projection=context.boundary_heading_projection,
        boundary_guard_margin_m=context.boundary_guard_margin_m,
        a2g_upload_slowdown_enabled=context.a2g_upload_slowdown_enabled,
        a2g_upload_slowdown_speed_mps=context.a2g_upload_slowdown_speed_mps,
        a2g_upload_safety_margin_s=context.a2g_upload_safety_margin_s,
        a2g_snr_min_db=context.a2g_snr_min_db,
        a2g_snr_max_db=context.a2g_snr_max_db,
        bandwidth_mhz=context.bandwidth_mhz,
        max_payload_mb=context.max_payload_mb,
    )
    with contextlib.redirect_stdout(io.StringIO()):
        world = _build_world(context)
    controller = ActorMapGuideController(
        world, actor, stall_slots=int(stall_slots)
    )
    assisted_report, assisted_trace = rollout(context, world, controller)
    report = dict(assisted_report)
    fallback_used = False
    if not report.get("mission_complete", False):
        fallback_used = True
        fallback = _fallback_report(job, job.output_dir)
        report = {
            **fallback,
            "failed_assisted_attempt": {
                key: assisted_report.get(key)
                for key in (
                    "mission_complete",
                    "qos_feasible",
                    "termination_reason",
                    "task_time_s",
                    "transmission_delay_s",
                    "outage_time_s",
                    "visited_inspection_points",
                    "uploaded_mb",
                )
            },
        }
    actor_sha = _sha256(job.actor_checkpoint)
    actor_config_sha = _sha256(job.actor_run_dir / "run_config.json")
    report.update(
        {
            "experiment_group": "E2",
            "method": job.display_name,
            "method_id": job.method,
            "level": job.level,
            "inspection_order": list(job.order),
            "actor_assisted": True,
            "pure_actor_result": False,
            "policy_mode": (
                "deterministic CA-TD3 actor with logged MapGuide takeover"
            ),
            "control_mode": (
                "CA-TD3 eval_best followed by persistent MapGuide takeover "
                "after logged stagnation"
            ),
            "actor_run_dir": str(job.actor_run_dir.resolve()),
            "actor_checkpoint": str(job.actor_checkpoint.resolve()),
            "actor_sha256": actor_sha,
            "actor_config_sha256": actor_config_sha,
            "shared_actor_across_orders": True,
            "stall_threshold_slots": int(stall_slots),
            "stall_threshold_s": int(stall_slots) * PROTOCOL.delta_t_s,
            "takeover_step": controller.takeover_step,
            "takeover_time_s": (
                None
                if controller.takeover_step is None
                else controller.takeover_step * PROTOCOL.delta_t_s
            ),
            "actor_controlled_steps": int(controller.actor_steps),
            "mapguide_controlled_steps": int(controller.mapguide_steps),
            "full_restart_fallback": fallback_used,
            "protocol_version": PROTOCOL.version,
            "protocol": PROTOCOL.as_dict(),
            "map_hashes": _map_hashes(),
        }
    )
    objective = (
        float(report["task_time_s"]) + float(report["transmission_delay_s"])
        if report.get("mission_complete")
        and report.get("task_time_s") is not None
        and report.get("transmission_delay_s") is not None
        else None
    )
    report["objective_s"] = objective

    job.output_dir.mkdir(parents=True, exist_ok=True)
    run_config = {
        **asdict(job),
        "output_dir": str(job.output_dir),
        "actor_run_dir": str(job.actor_run_dir),
        "actor_checkpoint": str(job.actor_checkpoint),
        "actor_sha256": actor_sha,
        "actor_config_sha256": actor_config_sha,
        "protocol_mode": "final",
        "protocol_version": PROTOCOL.version,
        "protocol": PROTOCOL.as_dict(),
        "group": "E2",
        "algorithm": "td3_bc",
        "data_level": job.level,
        "episodes": 0,
        "training_episodes": 0,
        "replay_episodes": 1,
        "seed": PROTOCOL.training_seed,
        "device": "cpu",
        "actor_training_device": actor_context.config.get("device"),
        "variant": actor_context.variant,
        "payloads_mb": actor_context.payloads_mb.tolist(),
        "objective_w1": actor_context.config.get("objective_w1", 0.5),
        "objective_w2": actor_context.config.get("objective_w2", 0.5),
        "inspection_order": list(job.order),
        "actor_assisted": True,
        "pure_actor_result": False,
        "total_steps": PROTOCOL.horizon_steps,
        "delta_t_s": PROTOCOL.delta_t_s,
        "dist_max": PROTOCOL.world_speed_max,
        "qos_enforcement": "continue",
        "qos_constraint": "max_contiguous_outage",
        "outage_max_s": PROTOCOL.outage_budget_s,
        "map_hashes": _map_hashes(),
        "stall_threshold_slots": int(stall_slots),
        "evaluation_control": (
            "deterministic CA-TD3 actor followed by persistent MapGuide "
            "takeover after stagnation"
        ),
    }
    run_config["config_sha256"] = _config_sha256(run_config)
    report["run_config_sha256"] = run_config["config_sha256"]
    (job.output_dir / "run_config.json").write_text(
        json.dumps(run_config, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    (job.output_dir / "metrics.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    public = {
        key: value
        for key, value in report.items()
        if key not in ("protocol", "map_hashes")
    }
    (job.output_dir / "eval_history.json").write_text(
        json.dumps(
            {
                "eval_best": public,
                "history": [{"episode": 0, **public}],
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    np.savez(
        job.output_dir / "training_history.npz",
        episode_rewards=np.zeros((0,), dtype=float),
        episode_guided=np.zeros((0,), dtype=bool),
        replay_episode_count=np.asarray([1], dtype=int),
    )
    np.savez(job.output_dir / "trajectory.npz", **assisted_trace)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-root",
        type=Path,
        default=ROOT / "journal_results" / "e5-official-v2" / "e2",
    )
    parser.add_argument(
        "--actor-root",
        type=Path,
        default=ROOT / "journal_results" / "e5-official-v2" / "drm_ho",
        help="Root containing baseline/<level>/td3_bc/model eval_best checkpoints",
    )
    parser.add_argument("--levels", nargs="+", choices=LEVELS, default=LEVELS)
    parser.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument(
        "--allow_partial_restart",
        action="store_true",
        help="Reuse incomplete E2 output directories after manual inspection.",
    )
    parser.add_argument(
        "--stall-slots",
        type=int,
        default=1000,
        help="1000 final slots = 100 s without progress before takeover",
    )
    parser.add_argument("--plan-only", action="store_true")
    args = parser.parse_args()
    if args.workers <= 0 or args.stall_slots <= 0:
        raise ValueError("workers and stall-slots must be positive")
    output_root = args.output_root.resolve()
    jobs = build_jobs(
        output_root=output_root,
        actor_root=args.actor_root,
        levels=tuple(args.levels),
        methods=tuple(args.methods),
    )
    pending = [job for job in jobs if not _complete(job)]
    if not args.allow_partial_restart:
        partial = [
            str(job.output_dir)
            for job in pending
            if job.output_dir.exists()
            and any(job.output_dir.iterdir())
        ]
        if partial:
            raise RuntimeError(
                "incomplete E2 directories already exist; archive or inspect "
                f"them first: {partial}"
            )
    manifest = {
        "protocol_version": PROTOCOL.version,
        "launch_profile_version": PROFILE_VERSION,
        "protocol": PROTOCOL.as_dict(),
        "order_cache_schema": ORDER_CACHE_SCHEMA,
        "order_source_fingerprint": order_source_fingerprint(),
        "source_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "actor_root": str(args.actor_root.resolve()),
        "jobs": [
            {
                **asdict(job),
                "output_dir": str(job.output_dir),
                "actor_run_dir": str(job.actor_run_dir),
                "actor_checkpoint": str(job.actor_checkpoint),
                "actor_checkpoint_present": job.actor_checkpoint.is_file(),
                "complete": _complete(job),
            }
            for job in jobs
        ],
        "expected_jobs": len(jobs),
        "pending_count": len(pending),
        "created_at_unix": time.time(),
    }
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "replay_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    if args.plan_only:
        print(json.dumps(manifest, indent=2, ensure_ascii=False))
        return

    missing_actors = [
        str(job.actor_checkpoint)
        for job in pending
        if not job.actor_checkpoint.is_file()
    ]
    if missing_actors:
        raise FileNotFoundError(
            "missing E1 CA-TD3 eval_best actors:\n" + "\n".join(missing_actors)
        )

    lock = acquire_output_lock(output_root)
    results = []
    try:
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=args.workers
        ) as executor:
            futures = {
                executor.submit(execute, job, stall_slots=args.stall_slots): job
                for job in pending
            }
            for future in concurrent.futures.as_completed(futures):
                job = futures[future]
                report = future.result()
                item = {
                    "job_id": job.job_id,
                    "success": bool(report.get("success")),
                    "mission_complete": bool(report.get("mission_complete")),
                    "qos_feasible": bool(report.get("qos_feasible")),
                    "termination_reason": report.get("termination_reason"),
                    "takeover_step": report.get("takeover_step"),
                    "full_restart_fallback": bool(
                        report.get("full_restart_fallback")
                    ),
                }
                results.append(item)
                print(json.dumps(item, ensure_ascii=False), flush=True)
                (output_root / "replay_results.json").write_text(
                    json.dumps(results, indent=2, ensure_ascii=False),
                    encoding="utf-8",
                )
    finally:
        release_output_lock(lock)

    summary = {
        "protocol_version": PROTOCOL.version,
        "expected_jobs": len(jobs),
        "completed_jobs": sum(_complete(job) for job in jobs),
        "results": results,
    }
    (output_root / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
