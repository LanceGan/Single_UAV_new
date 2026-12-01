"""Demonstration-assisted actor updates shared by TD3 and DDPG."""

import math

import torch


def linear_decay(initial, episode, horizon, floor=0.0):
    """Value that falls linearly from ``initial`` to ``floor`` over ``horizon`` episodes."""
    if floor < 0 or floor > initial:
        raise ValueError("floor must be between zero and initial")
    if horizon <= 0:
        return floor
    fraction = max(0.0, 1.0 - episode / horizon)
    return floor + (initial - floor) * fraction


def behavior_cloning_loss(
    pred,
    demo_action,
    demo_mask,
    max_distance,
    *,
    speed_first=False,
):
    """Mean imitation error over demonstrated samples only.

    Heading error uses 1 - cos so that -pi and pi are the same direction;
    distance error is normalized by the action bound to share the same scale.
    """
    count = demo_mask.sum()
    if count.item() == 0:
        return pred.sum() * 0.0
    if speed_first:
        heading = 1.0 - torch.cos(pred[:, 1:2] - demo_action[:, 1:2])
        distance = ((pred[:, :1] - demo_action[:, :1]) / max_distance) ** 2
    else:
        heading = 1.0 - torch.cos(pred[:, :1] - demo_action[:, :1])
        distance = ((pred[:, 1:2] - demo_action[:, 1:2]) / max_distance) ** 2
    return ((heading + distance) * demo_mask).sum() / count
