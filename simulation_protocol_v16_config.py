"""Isolated V15-algorithm experiment with ICC kinematics and progress reward."""

from simulation_protocol_v15_config import (
    PAYLOAD_HIGH_MB,
    PAYLOAD_LOW_MB,
    PAYLOAD_MEDIUM_MB,
    TRAINING_EPISODES,
    TRAINING_SEED,
)


PROTOCOL_VERSION = "v15-icc-positive-progress-kinematics-v1"

OVERRIDES = {
    "version": PROTOCOL_VERSION,
    "payload_low_mb": PAYLOAD_LOW_MB,
    "payload_medium_mb": PAYLOAD_MEDIUM_MB,
    "payload_high_mb": PAYLOAD_HIGH_MB,
    "training_seed": TRAINING_SEED,
    "training_episodes": TRAINING_EPISODES,
    "delta_t_s": 0.5,
    "horizon_steps": 2_000,
    "mission_horizon_s": 1_000.0,
    "speed_max_mps": 20.0,
    "acceptance_radius_m": 20.0,
    "arrival_mode": "segment",
}
