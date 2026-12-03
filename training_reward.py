"""Training-only map-aware reward shaping for the six DRL pipelines."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class TrainingRewardConfig:
    progress_weight: float = 4.0
    outage_risk_weight: float = 20.0
    upload_delay_weight: float = 10.0
    upload_rate_weight: float = 5.0
    upload_rate_reference_mb_s: float = 10.0

    def validate(self) -> None:
        values = tuple(self.__dict__.values())
        if any(float(value) < 0.0 for value in values):
            raise ValueError("training reward weights must be non-negative")
        if self.upload_rate_reference_mb_s <= 0.0:
            raise ValueError("upload rate reference must be positive")


def reward_config_from_args(args) -> TrainingRewardConfig:
    config = TrainingRewardConfig(
        progress_weight=float(getattr(args, "progress_weight", 4.0)),
        outage_risk_weight=float(
            getattr(args, "outage_risk_weight", 20.0)
        ),
        upload_delay_weight=float(
            getattr(args, "upload_delay_weight", 10.0)
        ),
        upload_rate_weight=float(
            getattr(args, "upload_rate_weight", 5.0)
        ),
        upload_rate_reference_mb_s=float(
            getattr(args, "upload_rate_reference_mb_s", 10.0)
        ),
    )
    config.validate()
    return config


def apply_training_reward_shaping(world, config: TrainingRewardConfig) -> float:
    """Add dense map behavior terms without changing the evaluation objective."""
    config.validate()
    delta_t = float(getattr(world, "delta_T", 0.1))
    outage_probability = float(
        getattr(world, "current_g2a_outage_probability", 0.0)
    )
    outage_risk_s = (
        -config.outage_risk_weight
        * max(0.0, min(1.0, outage_probability))
        * delta_t
    )

    pending_upload = bool(
        not getattr(world, "transmit", True)
        and float(getattr(world, "data_size", 0.0)) > 0.0
    )
    upload_delay_s = (
        -config.upload_delay_weight * delta_t if pending_upload else 0.0
    )
    upload_rate_s = 0.0
    if pending_upload and not bool(getattr(world, "a2g_blind", True)):
        normalized_rate = min(
            max(float(getattr(world, "data_rate", 0.0)), 0.0)
            / config.upload_rate_reference_mb_s,
            1.0,
        )
        upload_rate_s = (
            config.upload_rate_weight * normalized_rate * delta_t
        )

    total = 0.0
    for name, value in (
        ("map_outage_risk", outage_risk_s),
        ("upload_delay", upload_delay_s),
        ("map_upload_rate", upload_rate_s),
    ):
        if value:
            total += float(world.add_scaled_term(name, value))
    return total
