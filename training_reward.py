"""Training-only map-aware reward shaping for the six DRL pipelines."""

from __future__ import annotations

from dataclasses import dataclass

from evaluation_protocol import data_rate_mb_s


ICC_STABILIZED_REWARD_PROFILE = "icc_stabilized"
ICC_STABILIZED_CONTIGUOUS_OUTAGE_PENALTY_CAP = 1.0
# Raw values are multiplied by World.REWARD_SCALE (0.01).  The resulting
# per-episode sparse terms are therefore +20 per inspection point, +2000 for
# a QoS-feasible completion, -2000 for timeout/incomplete/infeasible
# completion, and an additional -1000 on the first QoS violation.
ICC_STABILIZED_REWARD_OVERRIDES = {
    "ARRIVAL_REWARD": 2000.0,
    "INFEASIBLE_PENALTY": 200000.0,
    "QOS_VIOLATION_PENALTY": 100000.0,
    "FEASIBLE_COMPLETION_REWARD": 200000.0,
    "INFEASIBLE_COMPLETION_PENALTY": 200000.0,
}


def reward_profile_overrides(reward_profile: str) -> dict[str, float]:
    """Return explicit World reward-constant overrides for a profile."""
    if reward_profile == ICC_STABILIZED_REWARD_PROFILE:
        return dict(ICC_STABILIZED_REWARD_OVERRIDES)
    return {}


@dataclass(frozen=True)
class TrainingRewardConfig:
    progress_weight: float = 4.0
    progress_speed_weight: float = 0.0
    outage_risk_weight: float = 20.0
    contiguous_outage_weight: float = 0.0
    contiguous_outage_penalty_cap: float | None = None
    a2g_potential_weight: float = 0.0
    a2g_upload_margin_weight: float = 0.0
    a2g_upload_safety_margin_s: float = 2.0
    upload_delay_weight: float = 10.0
    upload_rate_weight: float = 5.0
    upload_rate_reference_mb_s: float = 10.0

    def validate(self) -> None:
        values = tuple(
            value
            for key, value in self.__dict__.items()
            if key != "contiguous_outage_penalty_cap"
        )
        if any(float(value) < 0.0 for value in values):
            raise ValueError("training reward weights must be non-negative")
        if self.contiguous_outage_penalty_cap is not None:
            cap = float(self.contiguous_outage_penalty_cap)
            if not cap > 0.0:
                raise ValueError(
                    "contiguous_outage_penalty_cap must be positive when set"
                )
        if not 0.0 <= self.progress_speed_weight <= 1.0:
            raise ValueError("progress_speed_weight must be in [0, 1]")
        if self.upload_rate_reference_mb_s <= 0.0:
            raise ValueError("upload rate reference must be positive")
        if self.a2g_upload_safety_margin_s < 0.0:
            raise ValueError("A2G upload safety margin must be non-negative")


def reward_config_from_args(args) -> TrainingRewardConfig:
    reward_profile = str(getattr(args, "reward_profile", "current"))
    explicit_outage_cap = getattr(
        args,
        "contiguous_outage_penalty_cap",
        None,
    )
    if reward_profile == ICC_STABILIZED_REWARD_PROFILE:
        outage_cap = (
            ICC_STABILIZED_CONTIGUOUS_OUTAGE_PENALTY_CAP
            if explicit_outage_cap is None
            else float(explicit_outage_cap)
        )
    else:
        outage_cap = (
            None
            if explicit_outage_cap is None
            else float(explicit_outage_cap)
        )
    config = TrainingRewardConfig(
        progress_weight=float(getattr(args, "progress_weight", 4.0)),
        progress_speed_weight=float(
            getattr(args, "progress_speed_weight", 0.0)
        ),
        outage_risk_weight=float(
            getattr(args, "outage_risk_weight", 20.0)
        ),
        contiguous_outage_weight=float(
            getattr(args, "contiguous_outage_weight", 0.0)
        ),
        contiguous_outage_penalty_cap=outage_cap,
        a2g_potential_weight=float(
            getattr(args, "a2g_potential_weight", 0.0)
        ),
        a2g_upload_margin_weight=float(
            getattr(args, "a2g_upload_margin_weight", 0.0)
        ),
        a2g_upload_safety_margin_s=float(
            getattr(args, "a2g_upload_safety_margin_s", 2.0)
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


def apply_world_reward_profile(world, reward_profile: str) -> dict:
    """Apply the sparse outcome terms selected by a reward profile."""
    for attribute, value in reward_profile_overrides(reward_profile).items():
        setattr(world, attribute, float(value))
    required_attributes = (
        "ARRIVAL_REWARD",
        "COMPLETION_REWARD",
        "INFEASIBLE_PENALTY",
        "QOS_VIOLATION_PENALTY",
        "FEASIBLE_COMPLETION_REWARD",
        "INFEASIBLE_COMPLETION_PENALTY",
    )
    if not all(hasattr(world, attribute) for attribute in required_attributes):
        return {}
    return {
        "arrival_reward": float(world.ARRIVAL_REWARD),
        "completion_reward": float(world.COMPLETION_REWARD),
        "infeasible_penalty": float(world.INFEASIBLE_PENALTY),
        "qos_violation_penalty": float(world.QOS_VIOLATION_PENALTY),
        "feasible_completion_reward": float(
            world.FEASIBLE_COMPLETION_REWARD
        ),
        "infeasible_completion_penalty": float(
            world.INFEASIBLE_COMPLETION_PENALTY
        ),
    }


def apply_training_reward_shaping(
    world,
    config: TrainingRewardConfig,
    *,
    previous_a2g_snr_db=None,
) -> float:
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
    contiguous_outage_s = float(
        getattr(world, "current_contiguous_outage_s", 0.0)
    )
    outage_limit_s = float(
        getattr(
            world,
            "state_outage_max_s",
            getattr(world, "outage_max_s", 0.0),
        )
    )
    is_outage = outage_probability >= float(
        getattr(world, "outage_probability_threshold", 1.0)
    )
    contiguous_outage_risk_s = 0.0
    if is_outage and outage_limit_s > 0.0 and contiguous_outage_s > 0.0:
        normalized_usage = contiguous_outage_s / outage_limit_s
        if config.contiguous_outage_penalty_cap is not None:
            normalized_usage = min(
                normalized_usage,
                float(config.contiguous_outage_penalty_cap),
            )
        contiguous_outage_risk_s = (
            -config.contiguous_outage_weight
            * normalized_usage
            * normalized_usage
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
    a2g_potential_s = 0.0
    if (
        config.a2g_potential_weight > 0.0
        and pending_upload
        and not bool(getattr(world, "a2g_blind", True))
        and previous_a2g_snr_db is not None
    ):
        bandwidth_mhz = float(getattr(world, "BandWidth", 10.0))
        reference_rate = config.upload_rate_reference_mb_s
        previous_rate = data_rate_mb_s(
            float(previous_a2g_snr_db),
            bandwidth_mhz,
        )
        current_rate = data_rate_mb_s(
            float(getattr(world, "current_a2g_snr", 0.0)),
            bandwidth_mhz,
        )
        potential_delta = (
            current_rate - previous_rate
        ) / reference_rate
        a2g_potential_s = (
            config.a2g_potential_weight * potential_delta
        )
    a2g_upload_margin_s = 0.0
    if (
        config.a2g_upload_margin_weight > 0.0
        and pending_upload
        and not bool(getattr(world, "a2g_blind", True))
    ):
        bandwidth_mhz = float(getattr(world, "BandWidth", 10.0))
        mean_rate_mb_s = data_rate_mb_s(
            float(getattr(world, "current_a2g_snr", 0.0)),
            bandwidth_mhz,
        )
        upload_time_s = float(getattr(world, "data_size", 0.0)) / max(
            mean_rate_mb_s,
            1e-12,
        )
        remaining_distance_m = max(
            0.0,
            float(getattr(world, "target_dis", 0.0)) * 100.0
            - float(getattr(world, "distance", 0.0)) * 100.0,
        )
        executed_speed_mps = float(
            getattr(world, "last_executed_speed_mps", 0.0)
        )
        arrival_time_s = (
            remaining_distance_m / executed_speed_mps
            if executed_speed_mps > 1e-9
            else float("inf")
        )
        upload_margin_s = arrival_time_s - upload_time_s
        setattr(world, "last_upload_margin_s", upload_margin_s)
        deficit_s = max(
            0.0,
            config.a2g_upload_safety_margin_s - upload_margin_s,
        )
        a2g_upload_margin_s = (
            -config.a2g_upload_margin_weight
            * deficit_s
            * deficit_s
            * delta_t
        )

    total = 0.0
    for name, value in (
        ("map_outage_risk", outage_risk_s),
        ("contiguous_outage_risk", contiguous_outage_risk_s),
        ("upload_delay", upload_delay_s),
        ("map_upload_rate", upload_rate_s),
        ("a2g_potential", a2g_potential_s),
        ("a2g_upload_margin", a2g_upload_margin_s),
    ):
        if value:
            total += float(world.add_scaled_term(name, value))
    return total
