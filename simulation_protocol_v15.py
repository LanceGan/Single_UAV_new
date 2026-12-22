"""Side-by-side next-version protocol candidate.

The v14 ``simulation_protocol.PROTOCOL`` remains the authoritative frozen
protocol for existing paper results.  This module holds the explicitly
requested next-version payload and training-budget changes without mutating
v14 reproducibility.
"""

from __future__ import annotations

from simulation_protocol import PROTOCOL_V14
from simulation_protocol import load_protocol
from simulation_protocol_v15_config import (
    OVERRIDES,
    PAYLOAD_HIGH_MB,
    PAYLOAD_LOW_MB,
    PAYLOAD_MEDIUM_MB,
    PROTOCOL_VERSION,
    TRAINING_EPISODES,
    TRAINING_SEED,
)


PROTOCOL_V15 = load_protocol(
    overrides=OVERRIDES
)


def validate_side_by_side_versions() -> None:
    if PROTOCOL_V14.training_episodes != 1000:
        raise ValueError("frozen v14 training episode count drifted")
    if PROTOCOL_V14.training_seed != 1:
        raise ValueError("frozen v14 training seed drifted")
    if PROTOCOL_V15.training_episodes != TRAINING_EPISODES:
        raise ValueError("v15 training episode count mismatch")
    if PROTOCOL_V15.training_seed != TRAINING_SEED:
        raise ValueError("v15 training seed mismatch")
    if tuple(PROTOCOL_V15.payloads("low")) != PAYLOAD_LOW_MB:
        raise ValueError("v15 Low payload mismatch")
    if tuple(PROTOCOL_V15.payloads("medium")) != PAYLOAD_MEDIUM_MB:
        raise ValueError("v15 Medium payload mismatch")
    if tuple(PROTOCOL_V15.payloads("high")) != PAYLOAD_HIGH_MB:
        raise ValueError("v15 High payload mismatch")


validate_side_by_side_versions()
