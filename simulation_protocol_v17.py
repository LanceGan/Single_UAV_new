"""Side-by-side V15 half-step training protocol."""

from __future__ import annotations

from simulation_protocol import load_protocol
from simulation_protocol_v17_config import (
    OVERRIDES,
    PROTOCOL_VERSION,
)


PROTOCOL_V17 = load_protocol(overrides=OVERRIDES)


def validate_v17_protocol() -> None:
    if PROTOCOL_V17.version != PROTOCOL_VERSION:
        raise ValueError("v17 protocol version mismatch")
    if PROTOCOL_V17.delta_t_s != 0.5:
        raise ValueError("v17 protocol must use 0.5 s slots")
    if PROTOCOL_V17.horizon_steps != 2000:
        raise ValueError("v17 protocol must use 2000 training steps")
    if PROTOCOL_V17.mission_horizon_s != 1000.0:
        raise ValueError("v17 physical mission horizon must remain 1000 s")


validate_v17_protocol()
