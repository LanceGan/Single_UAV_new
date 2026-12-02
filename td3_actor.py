"""TD3 actor network without device initialization side effects."""

import math

import torch
import torch.nn as nn


class Actor(nn.Module):
    def __init__(self, state_dim, action_dim, net_width, maxaction):
        super().__init__()
        self.l1 = nn.Linear(state_dim, net_width)
        self.l2 = nn.Linear(net_width, net_width)
        self.l3 = nn.Linear(net_width, net_width)
        self.l4 = nn.Linear(net_width, action_dim)
        self.maxaction = maxaction

    def forward(self, state):
        action = torch.tanh(self.l1(state))
        action = torch.tanh(self.l2(action))
        action = torch.tanh(self.l3(action))
        raw = torch.tanh(self.l4(action))
        angle = raw[:, :1] * self.maxaction[0]
        distance = (raw[:, 1:2] + 1.0) * 0.5 * self.maxaction[1]
        return torch.cat([angle, distance], dim=1)


class FinalActor(nn.Module):
    """Actor whose output order is the paper-defined ``[speed, heading]``."""

    def __init__(self, state_dim, action_dim, net_width, maxaction):
        super().__init__()
        self.l1 = nn.Linear(state_dim, net_width)
        self.l2 = nn.Linear(net_width, net_width)
        self.l3 = nn.Linear(net_width, net_width)
        self.l4 = nn.Linear(net_width, action_dim)
        self.maxaction = maxaction

    def forward(self, state):
        action = torch.tanh(self.l1(state))
        action = torch.tanh(self.l2(action))
        action = torch.tanh(self.l3(action))
        raw = torch.tanh(self.l4(action))
        speed = (raw[:, :1] + 1.0) * 0.5 * self.maxaction[0]
        heading = raw[:, 1:2] * self.maxaction[1]
        return torch.cat([speed, heading], dim=1)


class TargetBearingResidualActor(nn.Module):
    """Final-protocol actor with an absolute-action output.

    The heading is parameterized as target bearing plus a learned residual, but
    the returned action remains the paper-defined ``[speed_mps, heading_rad]``.
    """

    def __init__(
        self,
        state_dim,
        net_width,
        maxaction,
        heading_residual_limit_rad=math.pi,
    ):
        super().__init__()
        self.l1 = nn.Linear(state_dim, net_width)
        self.l2 = nn.Linear(net_width, net_width)
        self.l3 = nn.Linear(net_width, net_width)
        self.speed_head = nn.Linear(net_width, 1)
        self.heading_residual_head = nn.Linear(net_width, 1)
        self.maxaction = maxaction
        self.heading_residual_limit_rad = float(heading_residual_limit_rad)
        if not 0.0 < self.heading_residual_limit_rad <= math.pi:
            raise ValueError(
                "heading_residual_limit_rad must be in (0, pi]"
            )
        nn.init.zeros_(self.heading_residual_head.weight)
        nn.init.zeros_(self.heading_residual_head.bias)

    def forward(self, state):
        hidden = torch.tanh(self.l1(state))
        hidden = torch.tanh(self.l2(hidden))
        hidden = torch.tanh(self.l3(hidden))
        speed_raw = torch.tanh(self.speed_head(hidden))
        heading_raw = torch.tanh(self.heading_residual_head(hidden))[:, 0]
        speed = (speed_raw + 1.0) * 0.5 * self.maxaction[0]
        target_bearing = torch.atan2(state[:, 3], state[:, 2])
        heading = (
            target_bearing
            + heading_raw * self.heading_residual_limit_rad
        )
        heading = torch.atan2(torch.sin(heading), torch.cos(heading))
        return torch.cat([speed, heading.unsqueeze(1)], dim=1)
