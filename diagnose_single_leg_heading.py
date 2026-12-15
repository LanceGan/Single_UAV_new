"""Isolate first-leg heading learning with MapGuide BC and DAgger."""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import math
import random
from pathlib import Path

import numpy as np
import torch

from demonstration import behavior_cloning_loss
from map_guidance import MapGuide
from simulation_protocol import PROTOCOL
from td3_actor import FinalActor
from training_actions import demonstration_action
from World import World


ROOT = Path(__file__).resolve().parent


def make_world(order):
    world = World(
        length=PROTOCOL.world_length,
        width=PROTOCOL.world_length,
        uav_num=1,
        dist_max=PROTOCOL.world_speed_max,
        delta_t=PROTOCOL.delta_t_s,
        t=3000,
        uav_h=PROTOCOL.uav_altitude_m / 100.0,
        data_sizes=PROTOCOL.payloads("low"),
        outage_max_s=PROTOCOL.outage_budget_s,
        ini_loc=PROTOCOL.start_world,
        end_loc=PROTOCOL.end_world,
        users_name="results/datas/Users_8.txt",
        BS_loc=PROTOCOL.gbs_world,
        traverse_sequence=order,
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


def wrapped_angle(value):
    return math.atan2(math.sin(value), math.cos(value))


def make_actor(seed):
    torch.manual_seed(seed)
    max_action = torch.tensor(
        [PROTOCOL.speed_max_mps, math.pi],
        dtype=torch.float32,
    )
    return FinalActor(World.BASE_STATE_DIM, 2, 256, max_action).cpu()


def actor_action(actor, state):
    with torch.no_grad():
        return actor(
            torch.as_tensor(state, dtype=torch.float32).unsqueeze(0)
        )[0].numpy()


def collect_teacher_demonstration(order, max_steps):
    world, state, step = make_world(order)
    guide = MapGuide(world, use_a2g=True)
    states, actions = [], []
    min_distance_m = float("inf")
    with contextlib.redirect_stdout(io.StringIO()):
        while step < max_steps and world.Traverse_order == 0:
            action = demonstration_action(world, guide, "mapguide")
            states.append(np.asarray(state, dtype=np.float32).copy())
            actions.append(np.asarray(action, dtype=np.float32).copy())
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
            if done:
                break
    return (
        np.asarray(states, dtype=np.float32),
        np.asarray(actions, dtype=np.float32),
        evaluate_metrics(world, step, states, actions, min_distance_m),
    )


def train_actor(actor, states, actions, *, updates, seed):
    optimizer = torch.optim.Adam(actor.parameters(), lr=1e-3)
    rng = np.random.default_rng(seed)
    states_t = torch.as_tensor(states, dtype=torch.float32)
    actions_t = torch.as_tensor(actions, dtype=torch.float32)
    mask = torch.ones((len(states_t), 1), dtype=torch.float32)
    actor.train()
    for _ in range(int(updates)):
        indices = rng.integers(0, len(states_t), size=min(128, len(states_t)))
        prediction = actor(states_t[indices])
        loss = behavior_cloning_loss(
            prediction,
            actions_t[indices],
            mask[: len(indices)],
            PROTOCOL.speed_max_mps,
            speed_first=True,
        )
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), 10.0)
        optimizer.step()
    actor.eval()
    return float(loss.detach())


def evaluate_metrics(world, step, states, actions, min_distance_m=None):
    if min_distance_m is None:
        min_distance_m = float(world.min_target_distance * 100.0)
    return {
        "success": bool(world.Traverse_order >= 1),
        "steps": int(step),
        "time_s": float(step * PROTOCOL.delta_t_s),
        "min_target_distance_m": float(min_distance_m),
        "position_xy_m": [
            float(world.UAVs[0].x * 100.0),
            float(world.UAVs[0].y * 100.0),
        ],
        "boundary_violations": int(world.boundary_clip_count),
        "max_contiguous_outage_s": float(world.max_contiguous_outage_s),
        "samples": int(len(states)),
    }


def rollout_actor(actor, order, *, max_steps, collect_teacher=False):
    world, state, step = make_world(order)
    guide = MapGuide(world, use_a2g=True) if collect_teacher else None
    states, actions = [], []
    heading_errors = []
    boundary_steps = 0
    min_distance_m = float("inf")
    previous_boundary_count = world.boundary_clip_count
    with contextlib.redirect_stdout(io.StringIO()):
        while step < max_steps and world.Traverse_order == 0:
            target_bearing = math.atan2(
                world.target_loc[1] - world.UAVs[0].y,
                world.target_loc[0] - world.UAVs[0].x,
            )
            action = actor_action(actor, state)
            heading_errors.append(
                abs(wrapped_angle(float(action[1]) - target_bearing))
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
            if collect_teacher:
                states.append(np.asarray(state, dtype=np.float32).copy())
                actions.append(
                    np.asarray(
                        demonstration_action(world, guide, "mapguide"),
                        dtype=np.float32,
                    ).copy()
                )
            state, _, done, step, _ = world.step_inside(action, state, step)
            if world.boundary_clip_count > previous_boundary_count:
                boundary_steps += 1
            previous_boundary_count = world.boundary_clip_count
            if done:
                break
    metrics = evaluate_metrics(world, step, states, actions, min_distance_m)
    errors = np.asarray(heading_errors, dtype=float)
    metrics.update(
        {
            "mean_heading_error_rad": float(errors.mean()) if len(errors) else 0.0,
            "fraction_heading_error_le_30deg": (
                float(np.mean(errors <= math.pi / 6.0)) if len(errors) else 0.0
            ),
            "fraction_heading_error_ge_90deg": (
                float(np.mean(errors >= math.pi / 2.0)) if len(errors) else 0.0
            ),
            "fraction_steps_at_boundary": (
                float(boundary_steps / max(len(errors), 1))
            ),
        }
    )
    return metrics, states, actions


def make_analytic_dataset(order, samples, seed):
    rng = np.random.default_rng(seed)
    world, state, _ = make_world(order)
    target = np.asarray(world.target_loc, dtype=float)
    positions = rng.uniform(0.1, PROTOCOL.world_length - 0.1, size=(samples, 2))
    states = np.empty((samples, World.BASE_STATE_DIM), dtype=np.float32)
    actions = np.empty((samples, 2), dtype=np.float32)
    for index, position in enumerate(positions):
        world.UAVs[0].x, world.UAVs[0].y = map(float, position)
        location = position.reshape(1, 2)
        world.current_a2g_snr = world.get_date_rate_A2G(location)
        world.current_g2a_outage_probability = world.get_g2a_outage_probability(
            location
        )
        states[index] = world.observe(target)
        actions[index] = [
            PROTOCOL.speed_max_mps,
            math.atan2(target[1] - position[1], target[0] - position[0]),
        ]
    return states, actions


def offline_heading_metrics(actor, states, actions):
    with torch.no_grad():
        predictions = actor(
            torch.as_tensor(states, dtype=torch.float32)
        ).numpy()
    errors = np.abs(
        [
            wrapped_angle(float(predictions[index, 1] - actions[index, 1]))
            for index in range(len(predictions))
        ]
    )
    return {
        "mean_heading_error_rad": float(errors.mean()),
        "median_heading_error_rad": float(np.median(errors)),
        "fraction_heading_error_le_30deg": float(
            np.mean(errors <= math.pi / 6.0)
        ),
        "mean_speed_error_mps": float(
            np.mean(np.abs(predictions[:, 0] - actions[:, 0]))
        ),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--updates", type=int, default=2000)
    parser.add_argument("--dagger-iterations", type=int, default=3)
    parser.add_argument("--dagger-updates", type=int, default=1000)
    parser.add_argument("--max-steps", type=int, default=3000)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT
        / "journal_results"
        / "diagnostics"
        / "single_leg_heading_isolation",
    )
    args = parser.parse_args()
    torch.set_num_threads(1)
    random.seed(args.seed)
    np.random.seed(args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "models").mkdir(exist_ok=True)

    order = [1, 8, 6, 5, 7, 2, 3, 4]
    demo_states, demo_actions, teacher_metrics = collect_teacher_demonstration(
        order,
        args.max_steps,
    )
    actor = make_actor(args.seed)
    report = {
        "protocol": {
            "acceptance_radius_m": 10.0,
            "arrival_mode": "endpoint",
            "delta_t_s": PROTOCOL.delta_t_s,
            "speed_max_mps": PROTOCOL.speed_max_mps,
            "first_target": order[0],
            "max_steps": args.max_steps,
        },
        "teacher": teacher_metrics,
        "initial_actor": rollout_actor(
            actor,
            order,
            max_steps=args.max_steps,
        )[0],
    }

    bc_loss = train_actor(
        actor,
        demo_states,
        demo_actions,
        updates=args.updates,
        seed=args.seed,
    )
    report["behavior_cloning"] = {
        "loss": bc_loss,
        "metrics": rollout_actor(
            actor,
            order,
            max_steps=args.max_steps,
        )[0],
    }
    torch.save(actor.state_dict(), args.output / "models" / "bc_actor.pth")

    analytic_states, analytic_actions = make_analytic_dataset(
        order,
        samples=max(10000, args.updates * 5),
        seed=args.seed,
    )
    analytic_actor = make_actor(args.seed + 1000)
    analytic_loss = train_actor(
        analytic_actor,
        analytic_states,
        analytic_actions,
        updates=args.updates * 2,
        seed=args.seed + 1000,
    )
    report["analytic_target_bearing_bc"] = {
        "loss": analytic_loss,
        "offline": offline_heading_metrics(
            analytic_actor,
            analytic_states,
            analytic_actions,
        ),
        "metrics": rollout_actor(
            analytic_actor,
            order,
            max_steps=args.max_steps,
        )[0],
    }
    torch.save(
        analytic_actor.state_dict(),
        args.output / "models" / "analytic_target_bearing_actor.pth",
    )

    all_states = [demo_states]
    all_actions = [demo_actions]
    report["dagger"] = []
    for iteration in range(1, int(args.dagger_iterations) + 1):
        metrics, states, actions = rollout_actor(
            actor,
            order,
            max_steps=args.max_steps,
            collect_teacher=True,
        )
        if len(states):
            all_states.append(np.asarray(states, dtype=np.float32))
            all_actions.append(np.asarray(actions, dtype=np.float32))
        combined_states = np.concatenate(all_states, axis=0)
        combined_actions = np.concatenate(all_actions, axis=0)
        loss = train_actor(
            actor,
            combined_states,
            combined_actions,
            updates=args.dagger_updates,
            seed=args.seed + iteration,
        )
        post_metrics = rollout_actor(
            actor,
            order,
            max_steps=args.max_steps,
        )[0]
        report["dagger"].append(
            {
                "iteration": iteration,
                "data_collection_metrics": metrics,
                "loss": loss,
                "metrics": post_metrics,
                "dataset_size": int(len(combined_states)),
            }
        )
        if post_metrics["success"]:
            break
    torch.save(actor.state_dict(), args.output / "models" / "dagger_actor.pth")
    (args.output / "metrics.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
