"""Compare target-bearing and MapGuide pretraining across all mission legs."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
from pathlib import Path

import numpy as np
import torch

from demonstration import behavior_cloning_loss
from diagnose_single_leg_heading import (
    actor_action,
    make_actor,
    make_world,
    wrapped_angle,
)
from map_guidance import MapGuide
from simulation_protocol import PROTOCOL
from td3_actor import TargetBearingResidualActor
from World import World


ROOT = Path(__file__).resolve().parent
ORDER = (1, 8, 6, 5, 7, 2, 3, 4)
EVALUATION_POSITIONS_M = (
    PROTOCOL.start_xy_m,
    (100.0, 100.0),
    (1900.0, 100.0),
    (100.0, 1900.0),
    (1900.0, 1900.0),
)


def make_full_world():
    world = World(
        length=PROTOCOL.world_length,
        width=PROTOCOL.world_length,
        uav_num=1,
        dist_max=PROTOCOL.world_speed_max,
        delta_t=PROTOCOL.delta_t_s,
        t=PROTOCOL.horizon_steps,
        uav_h=PROTOCOL.uav_altitude_m / 100.0,
        data_sizes=PROTOCOL.payloads("low"),
        outage_max_s=PROTOCOL.outage_budget_s,
        ini_loc=PROTOCOL.start_world,
        end_loc=PROTOCOL.end_world,
        users_name="results/datas/Users_8.txt",
        BS_loc=PROTOCOL.gbs_world,
        traverse_sequence=ORDER,
        variant="baseline",
        outage_probability_threshold=PROTOCOL.outage_probability_threshold,
        qos_enforcement="continue",
        bandwidth_mhz=PROTOCOL.bandwidth_mhz,
        protocol_mode="final",
        acceptance_radius_override_m=10.0,
        arrival_mode="endpoint",
    )
    with contextlib.redirect_stdout(io.StringIO()):
        state, step = world.reset()
    return world, state, step


def set_world_state(world, position_m, target_m):
    world.UAVs[0].x = float(position_m[0]) / 100.0
    world.UAVs[0].y = float(position_m[1]) / 100.0
    world.target_loc = np.asarray(target_m, dtype=float) / 100.0
    location = np.asarray(position_m, dtype=float).reshape(1, 2) / 100.0
    world.current_a2g_snr = world.get_date_rate_A2G(location)
    world.current_g2a_outage_probability = world.get_g2a_outage_probability(
        location
    )
    world._final_previous_position = np.asarray(
        [world.UAVs[0].x, world.UAVs[0].y],
        dtype=float,
    )
    return world.observe(world.target_loc)


def make_analytic_dataset(samples, seed):
    rng = np.random.default_rng(seed)
    world, _, _ = make_world(ORDER)
    targets = np.asarray(PROTOCOL.inspection_xy_m, dtype=float)
    states = np.empty((samples, World.BASE_STATE_DIM), dtype=np.float32)
    actions = np.empty((samples, 2), dtype=np.float32)
    for index in range(samples):
        target = targets[int(rng.integers(0, len(targets)))]
        while True:
            bearing = rng.uniform(-math.pi, math.pi)
            radius = 10.0 ** rng.uniform(math.log10(20.0), math.log10(2000.0))
            position = target + radius * np.asarray(
                [math.cos(bearing), math.sin(bearing)]
            )
            if np.all(position >= 10.0) and np.all(position <= 1990.0):
                break
        states[index] = set_world_state(world, position, target)
        actions[index] = [
            PROTOCOL.speed_max_mps,
            math.atan2(target[1] - position[1], target[0] - position[0]),
        ]
    return states, actions


def make_residual_actor(seed):
    torch.manual_seed(seed)
    return TargetBearingResidualActor(
        World.BASE_STATE_DIM,
        256,
        [PROTOCOL.speed_max_mps, math.pi],
    ).cpu()


def collect_mapguide_full_mission(max_steps):
    world, state, step = make_full_world()
    guide = MapGuide(world, use_a2g=True)
    states, actions = [], []
    done = False
    terminal = False
    with contextlib.redirect_stdout(io.StringIO()):
        while not done and step < max_steps:
            action = guide.action()
            states.append(np.asarray(state, dtype=np.float32).copy())
            actions.append(np.asarray(action, dtype=np.float32).copy())
            state, _, done, step, terminal = world.step_inside(
                action,
                state,
                step,
            )
    report = full_mission_metrics(world, step, terminal, actions)
    report["samples"] = len(states)
    return (
        np.asarray(states, dtype=np.float32),
        np.asarray(actions, dtype=np.float32),
        report,
    )


def train_mixed_actor(
    actor,
    datasets,
    *,
    updates,
    seed,
    source_fractions,
    batch_size=128,
):
    rng = np.random.default_rng(seed)
    optimizer = torch.optim.Adam(actor.parameters(), lr=1e-3)
    tensors = [
        (
            torch.as_tensor(states, dtype=torch.float32),
            torch.as_tensor(actions, dtype=torch.float32),
        )
        for states, actions in datasets
    ]
    fractions = np.asarray(source_fractions, dtype=float)
    fractions /= fractions.sum()
    counts = np.floor(fractions * batch_size).astype(int)
    counts[np.argmax(fractions)] += batch_size - int(counts.sum())
    actor.train()
    final_loss = 0.0
    for _ in range(int(updates)):
        state_batches = []
        action_batches = []
        for (states_t, actions_t), count in zip(tensors, counts):
            indices = rng.integers(0, len(states_t), size=int(count))
            state_batches.append(states_t[indices])
            action_batches.append(actions_t[indices])
        states_batch = torch.cat(state_batches, dim=0)
        actions_batch = torch.cat(action_batches, dim=0)
        prediction = actor(states_batch)
        mask = torch.ones((len(states_batch), 1), dtype=torch.float32)
        final_loss = behavior_cloning_loss(
            prediction,
            actions_batch,
            mask,
            PROTOCOL.speed_max_mps,
            speed_first=True,
        )
        optimizer.zero_grad()
        final_loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), 10.0)
        optimizer.step()
    actor.eval()
    return float(final_loss.detach())


def evaluate_single_leg(actor, target_m, start_m, max_steps=3000):
    target_index = int(
        np.argmin(
            np.linalg.norm(
                np.asarray(PROTOCOL.inspection_xy_m)
                - np.asarray(target_m),
                axis=1,
            )
        )
    ) + 1
    world, _, step = make_world([target_index])
    state = set_world_state(world, start_m, target_m)
    heading_errors = []
    boundary_steps = 0
    min_distance_m = float("inf")
    previous_boundary = world.boundary_clip_count
    done = False
    with contextlib.redirect_stdout(io.StringIO()):
        while not done and step < max_steps:
            bearing = math.atan2(
                world.target_loc[1] - world.UAVs[0].y,
                world.target_loc[0] - world.UAVs[0].x,
            )
            action = actor_action(actor, state)
            heading_errors.append(
                abs(wrapped_angle(float(action[1]) - bearing))
            )
            min_distance_m = min(
                min_distance_m,
                float(
                    np.linalg.norm(
                        np.asarray([world.UAVs[0].x, world.UAVs[0].y])
                        - world.target_loc
                    )
                    * 100.0
                ),
            )
            state, _, done, step, _ = world.step_inside(action, state, step)
            if world.boundary_clip_count > previous_boundary:
                boundary_steps += 1
            previous_boundary = world.boundary_clip_count
    errors = np.asarray(heading_errors, dtype=float)
    return {
        "target": target_index,
        "start_m": list(map(float, start_m)),
        "success": bool(world.Traverse_order >= 1),
        "steps": int(step),
        "min_target_distance_m": float(min_distance_m),
        "boundary_violations": int(world.boundary_clip_count),
        "fraction_steps_at_boundary": float(
            boundary_steps / max(len(errors), 1)
        ),
        "mean_heading_error_rad": float(errors.mean()) if len(errors) else 0.0,
        "fraction_heading_error_ge_90deg": (
            float(np.mean(errors >= math.pi / 2.0)) if len(errors) else 0.0
        ),
    }


def evaluate_all_single_legs(actor):
    rows = []
    for target in PROTOCOL.inspection_xy_m:
        for start in EVALUATION_POSITIONS_M:
            if np.linalg.norm(np.asarray(start) - np.asarray(target)) < 50.0:
                continue
            rows.append(evaluate_single_leg(actor, target, start))
    return rows


def full_mission_metrics(world, step, terminal, actions):
    positions = np.asarray(actions, dtype=float)
    return {
        "success": bool(
            terminal
            and world.uploaded_data_mb
            >= float(PROTOCOL.payloads("low").sum()) - 1e-7
            and not world.qos_violated
        ),
        "terminal": bool(terminal),
        "visited_points": int(min(world.Traverse_order, len(ORDER))),
        "uploaded_mb": float(world.uploaded_data_mb),
        "T_s": float(step * PROTOCOL.delta_t_s),
        "tau_s": float(world.trans_delay * PROTOCOL.delta_t_s),
        "max_contiguous_outage_s": float(world.max_contiguous_outage_s),
        "qos_violated": bool(world.qos_violated),
        "boundary_violations": int(world.fa),
        "stall_steps": int(world.stall_steps),
        "action_speed_mean_mps": (
            float(positions[:, 0].mean()) if len(positions) else 0.0
        ),
    }


def rollout_full_mission(actor, max_steps=10000):
    world, state, step = make_full_world()
    actions = []
    heading_errors = []
    done = False
    terminal = False
    with contextlib.redirect_stdout(io.StringIO()):
        while not done and step < max_steps:
            bearing = math.atan2(
                world.target_loc[1] - world.UAVs[0].y,
                world.target_loc[0] - world.UAVs[0].x,
            )
            action = actor_action(actor, state)
            actions.append(np.asarray(action, dtype=float))
            heading_errors.append(
                abs(wrapped_angle(float(action[1]) - bearing))
            )
            state, _, done, step, terminal = world.step_inside(
                action,
                state,
                step,
            )
    metrics = full_mission_metrics(world, step, terminal, actions)
    errors = np.asarray(heading_errors, dtype=float)
    metrics["mean_heading_error_rad"] = (
        float(errors.mean()) if len(errors) else 0.0
    )
    metrics["fraction_heading_error_ge_90deg"] = (
        float(np.mean(errors >= math.pi / 2.0)) if len(errors) else 0.0
    )
    return metrics


def summarize_single_legs(rows):
    successes = sum(bool(row["success"]) for row in rows)
    return {
        "success_rate": successes / max(len(rows), 1),
        "successes": successes,
        "total": len(rows),
        "mean_steps": float(np.mean([row["steps"] for row in rows])),
        "mean_min_target_distance_m": float(
            np.mean([row["min_target_distance_m"] for row in rows])
        ),
        "mean_heading_error_rad": float(
            np.mean([row["mean_heading_error_rad"] for row in rows])
        ),
        "mean_fraction_steps_at_boundary": float(
            np.mean([row["fraction_steps_at_boundary"] for row in rows])
        ),
    }


def collect_actor_corrections(actor):
    states, actions = [], []
    for target in PROTOCOL.inspection_xy_m:
        for start in EVALUATION_POSITIONS_M:
            if np.linalg.norm(np.asarray(start) - np.asarray(target)) < 50.0:
                continue
            target_index = int(
                np.argmin(
                    np.linalg.norm(
                        np.asarray(PROTOCOL.inspection_xy_m)
                        - np.asarray(target),
                        axis=1,
                    )
                )
            ) + 1
            world, _, step = make_world([target_index])
            state = set_world_state(world, start, target)
            done = False
            with contextlib.redirect_stdout(io.StringIO()):
                while not done and step < 3000:
                    bearing = math.atan2(
                        world.target_loc[1] - world.UAVs[0].y,
                        world.target_loc[0] - world.UAVs[0].x,
                    )
                    states.append(np.asarray(state, dtype=np.float32).copy())
                    actions.append(
                        np.asarray(
                            [PROTOCOL.speed_max_mps, bearing],
                            dtype=np.float32,
                        )
                    )
                    action = actor_action(actor, state)
                    state, _, done, step, _ = world.step_inside(
                        action,
                        state,
                        step,
                    )
    return (
        np.asarray(states, dtype=np.float32),
        np.asarray(actions, dtype=np.float32),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", nargs="+", type=int, default=(1, 2, 3))
    parser.add_argument("--analytic-samples", type=int, default=24000)
    parser.add_argument("--updates", type=int, default=2000)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT
        / "journal_results"
        / "diagnostics"
        / "multi_target_navigation_pretraining",
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "models").mkdir(exist_ok=True)

    analytic_states, analytic_actions = make_analytic_dataset(
        args.analytic_samples,
        seed=args.seeds[0],
    )
    mapguide_states, mapguide_actions, mapguide_report = (
        collect_mapguide_full_mission(max_steps=10000)
    )
    datasets = {
        "analytic_only": ((analytic_states, analytic_actions),),
        "mapguide_only": ((mapguide_states, mapguide_actions),),
        "balanced_mix": (
            (analytic_states, analytic_actions),
            (mapguide_states, mapguide_actions),
        ),
    }
    fractions = {
        "analytic_only": (1.0,),
        "mapguide_only": (1.0,),
        "balanced_mix": (0.5, 0.5),
    }
    report = {
        "protocol": {
            "acceptance_radius_m": 10.0,
            "arrival_mode": "endpoint",
            "speed_max_mps": PROTOCOL.speed_max_mps,
            "delta_t_s": PROTOCOL.delta_t_s,
            "order": list(ORDER),
            "evaluation_positions_m": [
                list(map(float, position))
                for position in EVALUATION_POSITIONS_M
            ],
        },
        "dataset_sizes": {
            "analytic": len(analytic_states),
            "mapguide": len(mapguide_states),
        },
        "mapguide_teacher": mapguide_report,
        "methods": {},
    }
    for method, method_datasets in datasets.items():
        report["methods"][method] = []
        for seed in args.seeds:
            actor = make_actor(seed)
            loss = train_mixed_actor(
                actor,
                method_datasets,
                updates=args.updates,
                seed=seed,
                source_fractions=fractions[method],
            )
            single_leg_rows = evaluate_all_single_legs(actor)
            item = {
                "seed": int(seed),
                "loss": loss,
                "single_leg_summary": summarize_single_legs(single_leg_rows),
                "single_legs": single_leg_rows,
                "full_mission": rollout_full_mission(actor),
            }
            report["methods"][method].append(item)
            torch.save(
                actor.state_dict(),
                args.output / "models" / f"{method}_seed{seed}.pth",
            )
            print(
                json.dumps(
                    {
                        "method": method,
                        "seed": seed,
                        "single_leg_success_rate": item[
                            "single_leg_summary"
                        ]["success_rate"],
                        "full_mission_success": item["full_mission"]["success"],
                        "visited_points": item["full_mission"][
                            "visited_points"
                        ],
                    }
                ),
                flush=True,
            )

    report["target_bearing_residual_actor"] = []
    for seed in args.seeds:
        actor = make_residual_actor(seed)
        loss = train_mixed_actor(
            actor,
            ((analytic_states, analytic_actions),),
            updates=args.updates,
            seed=seed,
            source_fractions=(1.0,),
        )
        single_rows = evaluate_all_single_legs(actor)
        mapguide_mix_loss = train_mixed_actor(
            actor,
            (
                (analytic_states, analytic_actions),
                (mapguide_states, mapguide_actions),
            ),
            updates=500,
            seed=seed + 20,
            source_fractions=(0.9, 0.1),
        )
        mixed_rows = evaluate_all_single_legs(actor)
        item = {
            "seed": int(seed),
            "analytic_loss": loss,
            "analytic_single_leg_summary": summarize_single_legs(single_rows),
            "analytic_full_mission": rollout_full_mission(actor),
            "mapguide_mix_loss": mapguide_mix_loss,
            "mapguide_mix_single_leg_summary": summarize_single_legs(mixed_rows),
            "mapguide_mix_single_legs": mixed_rows,
            "mapguide_mix_full_mission": rollout_full_mission(actor),
        }
        report["target_bearing_residual_actor"].append(item)
        torch.save(
            actor.state_dict(),
            args.output
            / "models"
            / f"target_bearing_residual_seed{seed}.pth",
        )
        print(
            json.dumps(
                {
                    "method": "target_bearing_residual_actor",
                    "seed": seed,
                    "single_leg_success_rate": item[
                        "mapguide_mix_single_leg_summary"
                    ]["success_rate"],
                    "full_mission_success": item[
                        "mapguide_mix_full_mission"
                    ]["success"],
                    "visited_points": item[
                        "mapguide_mix_full_mission"
                    ]["visited_points"],
                }
            ),
            flush=True,
        )

    report["analytic_pretrain_then_dagger"] = []
    for seed in args.seeds:
        actor = make_actor(seed)
        base_loss = train_mixed_actor(
            actor,
            ((analytic_states, analytic_actions),),
            updates=args.updates,
            seed=seed,
            source_fractions=(1.0,),
        )
        refinements = []
        correction_states = np.empty((0, World.BASE_STATE_DIM), dtype=np.float32)
        correction_actions = np.empty((0, 2), dtype=np.float32)
        for iteration in range(1, 3):
            new_states, new_actions = collect_actor_corrections(actor)
            correction_states = np.concatenate(
                (correction_states, new_states),
                axis=0,
            )
            correction_actions = np.concatenate(
                (correction_actions, new_actions),
                axis=0,
            )
            loss = train_mixed_actor(
                actor,
                (
                    (analytic_states, analytic_actions),
                    (correction_states, correction_actions),
                ),
                updates=max(500, args.updates // 2),
                seed=seed + iteration,
                source_fractions=(0.5, 0.5),
            )
            single_rows = evaluate_all_single_legs(actor)
            refinements.append(
                {
                    "iteration": iteration,
                    "correction_samples": int(len(correction_states)),
                    "loss": loss,
                    "single_leg_summary": summarize_single_legs(single_rows),
                    "full_mission": rollout_full_mission(actor),
                }
            )
        mapguide_loss = train_mixed_actor(
            actor,
            (
                (analytic_states, analytic_actions),
                (correction_states, correction_actions),
                (mapguide_states, mapguide_actions),
            ),
            updates=500,
            seed=seed + 10,
            source_fractions=(0.45, 0.45, 0.10),
        )
        final_rows = evaluate_all_single_legs(actor)
        report["analytic_pretrain_then_dagger"].append(
            {
                "seed": int(seed),
                "base_loss": base_loss,
                "refinements": refinements,
                "mapguide_finetune_loss": mapguide_loss,
                "final_single_leg_summary": summarize_single_legs(final_rows),
                "final_single_legs": final_rows,
                "final_full_mission": rollout_full_mission(actor),
            }
        )
        torch.save(
            actor.state_dict(),
            args.output
            / "models"
            / f"analytic_pretrain_then_dagger_seed{seed}.pth",
        )
        print(
            json.dumps(
                {
                    "method": "analytic_pretrain_then_dagger",
                    "seed": seed,
                    "single_leg_success_rate": report[
                        "analytic_pretrain_then_dagger"
                    ][-1]["final_single_leg_summary"]["success_rate"],
                    "full_mission_success": report[
                        "analytic_pretrain_then_dagger"
                    ][-1]["final_full_mission"]["success"],
                    "visited_points": report[
                        "analytic_pretrain_then_dagger"
                    ][-1]["final_full_mission"]["visited_points"],
                }
            ),
            flush=True,
        )
    (args.output / "metrics.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    compact = {
        method: {
            "single_leg_success_mean": float(
                np.mean(
                    [
                        item["single_leg_summary"]["success_rate"]
                        for item in items
                    ]
                )
            ),
            "full_mission_successes": sum(
                bool(item["full_mission"]["success"]) for item in items
            ),
            "full_mission_visited_points": [
                int(item["full_mission"]["visited_points"]) for item in items
            ],
        }
        for method, items in report["methods"].items()
    }
    print(
        json.dumps(
            {"output": str(args.output), "summary": compact},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
