"""Immutable values that define the side-by-side v15 runtime protocol."""

PROTOCOL_VERSION = "paper-final-v13-relative-high-exploration-3000ep-seed42"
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

OVERRIDES = {
    "version": PROTOCOL_VERSION,
    "payload_low_mb": PAYLOAD_LOW_MB,
    "payload_medium_mb": PAYLOAD_MEDIUM_MB,
    "payload_high_mb": PAYLOAD_HIGH_MB,
    "training_seed": TRAINING_SEED,
    "training_episodes": TRAINING_EPISODES,
}
