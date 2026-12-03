"""Target-bearing navigation pretraining for residual-heading TD3 actors."""

from __future__ import annotations

import contextlib
import io
import math

import numpy as np
import torch

from demonstration import behavior_cloning_loss
from map_guidance import MapGuide
from simulation_protocol import PROTOCOL


def make_target_bearing_dataset(world, samples, seed):
    """Create random target-relative states labelled by direct target bearing."""
    if world.protocol_mode != "final":
        raise ValueError("target-bearing pretraining requires final protocol")
    samples = int(samples)
    if samples <= 0:
        raise ValueError("samples must be positive")
    world.reset()
    rng = np.random.default_rng(int(seed))
    targets = np.vstack(
        (
            np.asarray(
                [[user.x, user.y] for user in world.Users],
                dtype=float,
            ),
            np.asarray(world.end_loc, dtype=float).reshape(1, 2),
        )
    )
    states = np.empty((samples, world.state_dim), dtype=np.float32)
    actions = np.empty((samples, 2), dtype=np.float32)
    margin = 0.1
    for index in range(samples):
        target = targets[int(rng.integers(0, len(targets)))]
        while True:
            bearing = rng.uniform(-math.pi, math.pi)
            radius = 10.0 ** rng.uniform(
                math.log10(0.2),
                math.log10(world.length),
            )
            position = target + radius * np.asarray(
                [math.cos(bearing), math.sin(bearing)]
            )
            if np.all(position >= margin) and np.all(
                position <= np.asarray([world.length, world.width]) - margin
            ):
                break
        world.UAVs[0].x, world.UAVs[0].y = map(float, position)
        world.target_loc = target.copy()
        location = position.reshape(1, 2)
        world.current_a2g_snr = world.get_date_rate_A2G(location)
        world.current_g2a_outage_probability = (
            world.get_g2a_outage_probability(location)
        )
        states[index] = world.observe(target)
        actions[index] = [
            PROTOCOL.speed_max_mps,
            math.atan2(target[1] - position[1], target[0] - position[0]),
        ]
    world.reset()
    return states, actions


def make_g2a_safe_navigation_dataset(world):
    """Collect one complete G2A-aware, A2G-blind MapGuide trajectory.

    The resulting states/actions are used only as a navigation initializer.
    Evaluation executes the learned actor without a runtime guide.
    """
    if world.protocol_mode != "final":
        raise ValueError("safe navigation pretraining requires final protocol")
    before = np.random.get_state()
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            state, step = world.reset()
        guide = MapGuide(world, use_a2g=False)
        states = []
        actions = []
        done = False
        terminal = False
        while not done and step < world.T:
            action = np.asarray(guide.action(), dtype=np.float32)
            states.append(np.asarray(state, dtype=np.float32).copy())
            actions.append(action.copy())
            with contextlib.redirect_stdout(io.StringIO()):
                state, _, done, step, terminal = world.step_inside(
                    action,
                    state,
                    step,
                )
        if (
            not terminal
            or world.Traverse_order < len(world.Traverse)
            or world.uploaded_data_mb
            < float(np.sum(world.data_sizes)) - 1e-7
        ):
            raise RuntimeError(
                "G2A-safe navigation teacher did not complete the mission"
            )
        return (
            np.asarray(states, dtype=np.float32),
            np.asarray(actions, dtype=np.float32),
            {
                "time_s": float(step * world.delta_T),
                "transmission_delay_s": float(
                    world.trans_delay * world.delta_T
                ),
                "max_contiguous_outage_s": float(
                    world.max_contiguous_outage_s
                ),
                "uploaded_mb": float(world.uploaded_data_mb),
                "visited_points": int(world.Traverse_order),
            },
        )
    finally:
        np.random.set_state(before)
        world.reset()


def make_discrete_navigation_dataset(
    world,
    codec,
    samples,
    seed,
    *,
    outage_weight=2.0,
    speed_penalty=0.01,
):
    """Create discrete labels near the target bearing with one-step outage risk."""
    if world.protocol_mode != "final":
        raise ValueError("discrete navigation pretraining requires final protocol")
    samples = int(samples)
    if samples <= 0:
        raise ValueError("samples must be positive")
    if outage_weight < 0.0 or speed_penalty < 0.0:
        raise ValueError("risk weights must be non-negative")
    world.reset()
    rng = np.random.default_rng(int(seed))
    targets = np.vstack(
        (
            np.asarray(
                [[user.x, user.y] for user in world.Users],
                dtype=float,
            ),
            np.asarray(world.end_loc, dtype=float).reshape(1, 2),
        )
    )
    states = np.empty((samples, world.state_dim), dtype=np.float32)
    actions = np.empty(samples, dtype=np.int64)
    bounds = np.asarray([world.length, world.width], dtype=float)
    for index in range(samples):
        target = targets[int(rng.integers(0, len(targets)))]
        while True:
            bearing = rng.uniform(-math.pi, math.pi)
            radius = 10.0 ** rng.uniform(
                math.log10(0.2),
                math.log10(world.length),
            )
            position = target + radius * np.asarray(
                [math.cos(bearing), math.sin(bearing)]
            )
            if np.all(position >= 0.1) and np.all(position <= bounds - 0.1):
                break
        world.UAVs[0].x, world.UAVs[0].y = map(float, position)
        world.target_loc = target.copy()
        location = position.reshape(1, 2)
        world.current_a2g_snr = world.get_date_rate_A2G(location)
        world.current_g2a_outage_probability = (
            world.get_g2a_outage_probability(location)
        )
        states[index] = world.observe(target)
        actions[index] = discrete_safe_action_label(
            world,
            codec,
            outage_weight=outage_weight,
            speed_penalty=speed_penalty,
        )
    world.reset()
    return states, actions


def discrete_safe_action_label(
    world,
    codec,
    *,
    outage_weight=2.0,
    speed_penalty=0.01,
):
    """Choose a legal discrete move near the target bearing with low outage risk."""
    position = np.asarray(
        [world.UAVs[0].x, world.UAVs[0].y],
        dtype=float,
    )
    target = np.asarray(world.target_loc, dtype=float)
    target_bearing = math.atan2(
        target[1] - position[1],
        target[0] - position[0],
    )
    bounds = np.asarray([world.length, world.width], dtype=float)
    best_score = float("inf")
    best_action = 0
    for action_index in range(1, len(codec)):
        speed, heading = codec.decode(action_index)
        endpoint = position + (
            speed * world.delta_T / 100.0
        ) * np.asarray([math.cos(heading), math.sin(heading)])
        if np.any(endpoint < 0.0) or np.any(endpoint > bounds):
            continue
        heading_error = math.atan2(
            math.sin(heading - target_bearing),
            math.cos(heading - target_bearing),
        )
        outage_probability = world.get_g2a_outage_probability(
            endpoint.reshape(1, 2)
        )
        score = (
            heading_error**2
            + outage_weight * outage_probability
            + speed_penalty * (PROTOCOL.speed_max_mps - speed)
            / PROTOCOL.speed_max_mps
        )
        if score < best_score:
            best_score = score
            best_action = action_index
    return int(best_action)


def collect_discrete_dagger_dataset(
    world,
    codec,
    policy_action,
    *,
    outage_weight=2.0,
    max_steps=None,
):
    """Collect correction labels at states reached by the current discrete policy."""
    world.reset()
    states = []
    actions = []
    step = 0
    done = False
    limit = int(max_steps or world.T)
    while not done and step < limit:
        state = world.observe(world.target_loc)
        states.append(np.asarray(state, dtype=np.float32).copy())
        actions.append(
            discrete_safe_action_label(
                world,
                codec,
                outage_weight=outage_weight,
            )
        )
        action_index = int(policy_action(state))
        state, _, done, step, _ = world.step_inside(
            codec.decode(action_index),
            state,
            step,
        )
    return (
        np.asarray(states, dtype=np.float32),
        np.asarray(actions, dtype=np.int64),
    )


def pretrain_target_bearing_actor(
    actor,
    states,
    actions,
    *,
    updates,
    seed,
    batch_size=128,
    learning_rate=1e-3,
):
    updates = int(updates)
    if updates <= 0:
        return {"updates": 0, "loss": None, "samples": int(len(states))}
    if len(states) == 0:
        raise ValueError("cannot pretrain without samples")
    rng = np.random.default_rng(int(seed))
    device = next(actor.parameters()).device
    states_tensor = torch.as_tensor(
        np.asarray(states, dtype=np.float32),
        dtype=torch.float32,
        device=device,
    )
    actions_tensor = torch.as_tensor(
        np.asarray(actions, dtype=np.float32),
        dtype=torch.float32,
        device=device,
    )
    mask = torch.ones(
        (min(batch_size, len(states_tensor)), 1),
        dtype=torch.float32,
        device=device,
    )
    optimizer = torch.optim.Adam(actor.parameters(), lr=float(learning_rate))
    actor.train()
    loss_value = 0.0
    for _ in range(updates):
        indices = rng.integers(
            0,
            len(states_tensor),
            size=min(batch_size, len(states_tensor)),
        )
        prediction = actor(states_tensor[indices])
        loss = behavior_cloning_loss(
            prediction,
            actions_tensor[indices],
            mask,
            PROTOCOL.speed_max_mps,
            speed_first=True,
        )
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(actor.parameters(), 10.0)
        optimizer.step()
        loss_value = float(loss.detach())
    actor.eval()
    return {
        "updates": updates,
        "loss": loss_value,
        "samples": int(len(states)),
    }
