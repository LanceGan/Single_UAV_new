"""Side-by-side next-version protocol candidate.

The v14 ``simulation_protocol.PROTOCOL`` remains the authoritative frozen
protocol for existing paper results.  This module holds the explicitly
requested next-version payload and training-budget changes without mutating
v14 reproducibility.
"""

from __future__ import annotations

from simulation_protocol import PROTOCOL as PROTOCOL_V14
from simulation_protocol import load_protocol


PROTOCOL_VERSION = (
    "paper-final-v13-swapped-medium-high-3000ep-seed42"
)
TRAINING_EPISODES = 3000
TRAINING_SEED = 42

PAYLOAD_LOW_MB = (42.0, 57.0, 25.0, 34.0, 44.0, 23.0, 39.0, 36.0)
PAYLOAD_MEDIUM_MB = (73.0, 60.0, 136.0, 125.0, 55.0, 104.0, 63.0, 84.0)
PAYLOAD_HIGH_MB = (
    102.0,
    104.0,
    154.0,
    135.0,
    129.0,
    130.0,
    118.0,
    128.0,
)

PROTOCOL_V15 = load_protocol(
    overrides={
        "version": PROTOCOL_VERSION,
        "payload_low_mb": PAYLOAD_LOW_MB,
        "payload_medium_mb": PAYLOAD_MEDIUM_MB,
        "payload_high_mb": PAYLOAD_HIGH_MB,
        "training_seed": TRAINING_SEED,
        "training_episodes": TRAINING_EPISODES,
    }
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
