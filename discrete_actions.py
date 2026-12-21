"""Discrete target-relative actions for the Variant-A D3QN baseline."""

import math

import numpy as np


def _wrap_angle(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


class DiscreteActionCodec:
    """Map 33 action indices to ``[relative heading, distance]`` actions."""

    HEADING_COUNT = 16
    DISTANCES = (0.125, 0.25)
    ACTION_COUNT = 1 + HEADING_COUNT * len(DISTANCES)

    def __init__(self):
        headings = [_wrap_angle(2.0 * math.pi * index / self.HEADING_COUNT)
                    for index in range(self.HEADING_COUNT)]
        self._actions = np.asarray(
            [[0.0, 0.0]]
            + [[heading, distance] for distance in self.DISTANCES for heading in headings],
            dtype=np.float64,
        )

    @property
    def actions(self):
        return self._actions.copy()

    def __len__(self):
        return self.ACTION_COUNT

    def decode(self, action_index):
        action_index = int(action_index)
        if action_index < 0 or action_index >= len(self):
            raise IndexError(f"action index {action_index} is outside [0, {len(self)})")
        return self._actions[action_index].copy()

    def encode(self, action):
        """Snap a continuous ``[relative heading, distance]`` action to the nearest index.

        Distances below half of the smallest step mean no discrete move is a
        better match than hovering; headings snap on the circle, so pi and -pi
        resolve to the same action.
        """
        heading, distance = float(action[0]), float(action[1])
        if distance < self.DISTANCES[0] / 2.0:
            return 0
        distance_index = min(
            range(len(self.DISTANCES)), key=lambda index: abs(distance - self.DISTANCES[index])
        )
        step = 2.0 * math.pi / self.HEADING_COUNT
        heading_index = int(round(_wrap_angle(heading) / step)) % self.HEADING_COUNT
        return 1 + distance_index * self.HEADING_COUNT + heading_index

    def to_absolute(self, action_index, target_bearing):
        """Return an absolute heading for diagnostics; World Variant A decodes it itself."""
        heading, distance = self.decode(action_index)
        return np.asarray([_wrap_angle(float(target_bearing) + heading), distance], dtype=float)


FINAL_ACTION_SCHEMA_LEGACY = (
    "hover + 16 absolute headings at 10 and 20 m/s"
)
FINAL_ACTION_SCHEMA = (
    "hover (0 m/s) + 8 absolute headings at 5, 10, 15 and 20 m/s"
)


class FinalDiscreteActionCodec:
    """Hover plus eight absolute headings at four positive speeds.

    The final protocol defines the continuous action as ``[speed, heading]``.
    The discrete baseline therefore uses absolute headings and physical speed
    in m/s rather than the archived target-relative displacement encoding.
    Hover and the eight zero-speed headings are equivalent, so hover is stored
    once rather than duplicated.
    """

    HEADING_COUNT = 8
    SPEEDS_MPS = (0.0, 5.0, 10.0, 15.0, 20.0)
    MOVING_SPEEDS_MPS = SPEEDS_MPS[1:]
    ACTION_COUNT = 1 + HEADING_COUNT * len(MOVING_SPEEDS_MPS)

    def __init__(
        self,
        *,
        heading_count: int = HEADING_COUNT,
        moving_speeds_mps=MOVING_SPEEDS_MPS,
        schema: str | None = None,
    ):
        self.heading_count = int(heading_count)
        self.moving_speeds_mps = tuple(
            float(speed) for speed in moving_speeds_mps
        )
        if self.heading_count <= 0 or not self.moving_speeds_mps:
            raise ValueError("final discrete codec needs headings and moving speeds")
        if any(
            speed <= 0.0 or speed > 20.0
            for speed in self.moving_speeds_mps
        ):
            raise ValueError("final moving speeds must lie in (0, 20] m/s")
        if tuple(sorted(set(self.moving_speeds_mps))) != self.moving_speeds_mps:
            raise ValueError("final moving speeds must be unique and increasing")
        self.schema = FINAL_ACTION_SCHEMA if schema is None else str(schema)
        headings = [
            _wrap_angle(2.0 * math.pi * index / self.heading_count)
            for index in range(self.heading_count)
        ]
        self._actions = np.asarray(
            [[0.0, 0.0]]
            + [
                [speed, heading]
                for speed in self.moving_speeds_mps
                for heading in headings
            ],
            dtype=np.float64,
        )

    @property
    def actions(self):
        return self._actions.copy()

    def __len__(self):
        return len(self._actions)

    def decode(self, action_index):
        action_index = int(action_index)
        if action_index < 0 or action_index >= len(self):
            raise IndexError(f"action index {action_index} is outside [0, {len(self)})")
        return self._actions[action_index].copy()

    def encode(self, action):
        speed, heading = float(action[0]), float(action[1])
        if speed < self.moving_speeds_mps[0] / 2.0:
            return 0
        speed_index = min(
            range(len(self.moving_speeds_mps)),
            key=lambda index: abs(speed - self.moving_speeds_mps[index]),
        )
        step = 2.0 * math.pi / self.heading_count
        heading_index = int(round(_wrap_angle(heading) / step)) % self.heading_count
        return 1 + speed_index * self.heading_count + heading_index

    def to_absolute(self, action_index, target_bearing=None):
        return self.decode(action_index)


def final_discrete_action_codec(action_schema=None):
    """Return the final codec selected by a stored schema label."""
    if action_schema in (None, FINAL_ACTION_SCHEMA):
        return FinalDiscreteActionCodec()
    if action_schema == FINAL_ACTION_SCHEMA_LEGACY:
        return FinalDiscreteActionCodec(
            heading_count=16,
            moving_speeds_mps=(10.0, 20.0),
            schema=FINAL_ACTION_SCHEMA_LEGACY,
        )
    raise ValueError(f"unsupported final D3QN action schema: {action_schema!r}")
