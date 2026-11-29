"""Shared temporal and rate conventions for deterministic policy evaluation."""

from __future__ import annotations

import math


TRAINING_CONTROL_INTERVAL_S = 0.5
DEFAULT_EVAL_DELTA_T_S = 0.1
DEFAULT_POLICY_INTERVAL_S = TRAINING_CONTROL_INTERVAL_S
DEFAULT_BANDWIDTH_MHZ = 20.0
BYTES_PER_MEGABYTE = 8.0


def data_rate_mb_s(sinr_db: float, bandwidth_mhz: float) -> float:
    """Return a Shannon rate in MB/s from an SINR value in dB."""
    bandwidth_mhz = float(bandwidth_mhz)
    if bandwidth_mhz <= 0.0:
        raise ValueError("bandwidth_mhz must be positive")
    return (
        bandwidth_mhz
        * math.log2(1.0 + 10.0 ** (float(sinr_db) / 10.0))
        / BYTES_PER_MEGABYTE
    )


def equivalent_step_count(
    source_steps: int,
    source_delta_t_s: float = TRAINING_CONTROL_INTERVAL_S,
    target_delta_t_s: float = DEFAULT_EVAL_DELTA_T_S,
) -> int:
    """Scale a step count so the physical mission horizon remains unchanged."""
    source_steps = int(source_steps)
    source_delta_t_s = float(source_delta_t_s)
    target_delta_t_s = float(target_delta_t_s)
    if source_steps <= 0:
        raise ValueError("source_steps must be positive")
    if source_delta_t_s <= 0.0 or target_delta_t_s <= 0.0:
        raise ValueError("time-slot durations must be positive")
    scaled = source_steps * source_delta_t_s / target_delta_t_s
    rounded = int(round(scaled))
    if not math.isclose(scaled, rounded, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError("step scaling does not produce an integer slot count")
    return rounded


def action_repeat_count(
    policy_interval_s: float = DEFAULT_POLICY_INTERVAL_S,
    delta_t_s: float = DEFAULT_EVAL_DELTA_T_S,
) -> int:
    """Return how many integration slots one held policy command spans."""
    policy_interval_s = float(policy_interval_s)
    delta_t_s = float(delta_t_s)
    if policy_interval_s <= 0.0 or delta_t_s <= 0.0:
        raise ValueError("time-slot durations must be positive")
    ratio = policy_interval_s / delta_t_s
    rounded = int(round(ratio))
    if rounded <= 0 or not math.isclose(ratio, rounded, rel_tol=0.0, abs_tol=1e-9):
        raise ValueError("policy interval must be an integer multiple of delta_t")
    return rounded
