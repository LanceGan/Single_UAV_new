"""Shared temporal and rate conventions for deterministic policy evaluation."""

from __future__ import annotations

import math


TRAINING_CONTROL_INTERVAL_S = 0.5
DEFAULT_EVAL_DELTA_T_S = 0.1
DEFAULT_POLICY_INTERVAL_S = TRAINING_CONTROL_INTERVAL_S
DEFAULT_BANDWIDTH_MHZ = 10.0
BYTES_PER_MEGABYTE = 8.0
CONTIGUOUS_OUTAGE_MODE = "probability_weighted_since_last_recovery"


def update_probability_weighted_contiguous_outage(
    current_outage_s: float,
    outage_probability: float,
    delta_t_s: float,
    threshold: float,
) -> float:
    """Update the probability-weighted continuous outage state.

    A slot whose outage probability reaches ``threshold`` contributes
    ``outage_probability * delta_t_s`` to the current episode.  A recovered
    slot resets the episode to zero.  This is the discrete-time counterpart of
    integrating ``P_out`` from the most recent stable instant.
    """
    current_outage_s = float(current_outage_s)
    outage_probability = float(outage_probability)
    delta_t_s = float(delta_t_s)
    threshold = float(threshold)
    if current_outage_s < 0.0 or not math.isfinite(current_outage_s):
        raise ValueError("current outage must be finite and non-negative")
    if not 0.0 <= outage_probability <= 1.0:
        raise ValueError("outage probability must lie in [0, 1]")
    if delta_t_s <= 0.0 or not math.isfinite(delta_t_s):
        raise ValueError("delta_t_s must be finite and positive")
    if not 0.0 < threshold <= 1.0:
        raise ValueError("outage threshold must lie in (0, 1]")
    if outage_probability < threshold:
        return 0.0
    return current_outage_s + outage_probability * delta_t_s


def probability_weighted_contiguous_outage_trace(
    outage_probabilities,
    delta_t_s,
    threshold: float,
):
    """Return per-sample current and peak probability-weighted outage times.

    ``delta_t_s`` may be a scalar or an iterable with one interval per sample.
    Samples are processed in temporal order, so the first element starts an
    episode rather than contributing an interval before the first observation.
    """
    probabilities = [float(value) for value in outage_probabilities]
    if isinstance(delta_t_s, (int, float)):
        intervals = [float(delta_t_s)] * len(probabilities)
    else:
        intervals = [float(value) for value in delta_t_s]
        if len(intervals) != len(probabilities):
            raise ValueError(
                "delta_t_s must provide one interval for every outage sample"
            )
    current_values = []
    peak_values = []
    current = 0.0
    peak = 0.0
    for probability, delta_t in zip(probabilities, intervals):
        current = update_probability_weighted_contiguous_outage(
            current,
            probability,
            delta_t,
            threshold,
        )
        peak = max(peak, current)
        current_values.append(current)
        peak_values.append(peak)
    return current_values, peak_values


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
