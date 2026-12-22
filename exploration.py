"""Goal-directed, action-specific exploration for UAV navigation."""

import math

import numpy as np


def exploration_scales(
    episode,
    total_episodes,
    target_distance,
    *,
    angle_start=0.3,
    angle_end=0.05,
    distance_start=0.05,
    distance_end=0.01,
    decay_fraction=0.6,
    boost=1.0,
):
    """Return bounded heading/speed exploration scales.

    Defaults preserve the v14 guided schedule.  v15 passes explicit start/end
    values and a slower decay horizon.
    """
    if (
        angle_start <= 0.0
        or angle_end <= 0.0
        or angle_end > angle_start
        or distance_start <= 0.0
        or distance_end <= 0.0
        or distance_end > distance_start
    ):
        raise ValueError(
            "exploration start values must be >= positive end values"
        )
    if not 0.0 < float(decay_fraction) <= 1.0:
        raise ValueError("decay_fraction must be in (0, 1]")
    if float(boost) <= 0.0:
        raise ValueError("boost must be positive")
    fraction = min(
        max(
            episode / max(float(decay_fraction) * total_episodes, 1),
            0.0,
        ),
        1.0,
    )
    angle_noise = max(
        float(angle_end),
        float(angle_start)
        + (float(angle_end) - float(angle_start)) * fraction,
    ) * float(boost)
    distance_noise = max(
        float(distance_end),
        float(distance_start)
        + (float(distance_end) - float(distance_start)) * fraction,
    ) * float(boost)
    if target_distance <= 1.0:
        angle_noise = min(angle_noise, float(angle_end))
        distance_noise = min(distance_noise, float(distance_end))
    return angle_noise, distance_noise


class StagnationBoost:
    """Increase exploration when recent episode reward improves too slowly."""

    def __init__(
        self,
        *,
        window=50,
        patience=3,
        boost_factor=1.5,
        max_boost=2.0,
        improvement_tolerance=1e-3,
    ):
        if int(window) <= 0 or int(patience) <= 0:
            raise ValueError("window and patience must be positive")
        if float(boost_factor) <= 1.0 or float(max_boost) < 1.0:
            raise ValueError("boost values must be at least one")
        self.window = int(window)
        self.patience = int(patience)
        self.boost_factor = float(boost_factor)
        self.max_boost = float(max_boost)
        self.improvement_tolerance = float(improvement_tolerance)
        self.reward_history = []
        self.multiplier = 1.0
        self.stagnation_count = 0
        self.last_average = -math.inf

    def update(self, episode_reward):
        self.reward_history.append(float(episode_reward))
        if len(self.reward_history) < self.window:
            return self.multiplier
        current_average = float(
            sum(self.reward_history[-self.window :]) / self.window
        )
        if current_average <= self.last_average + self.improvement_tolerance:
            self.stagnation_count += 1
            if self.stagnation_count >= self.patience:
                self.multiplier = min(
                    self.max_boost,
                    self.multiplier * self.boost_factor,
                )
                self.stagnation_count = 0
        else:
            self.stagnation_count = 0
        self.last_average = current_average
        return self.multiplier


def guided_action(current_pos, target_pos, angle_noise, max_distance, rng):
    delta = np.asarray(target_pos, dtype=float) - np.asarray(current_pos, dtype=float)
    heading = math.atan2(delta[1], delta[0]) + rng.normal(0.0, angle_noise)
    return np.array([np.clip(heading, -math.pi, math.pi), max_distance])


def upload_guided_action(current_pos, angle_noise, max_distance, location_score, rng):
    current_pos = np.asarray(current_pos, dtype=float)
    headings = np.linspace(-math.pi, math.pi, 16, endpoint=False)
    scores = [location_score(current_pos + max_distance * np.array([math.cos(h), math.sin(h)])) for h in headings]
    heading = headings[int(np.argmax(scores))] + rng.normal(0.0, angle_noise)
    return np.array([np.clip(heading, -math.pi, math.pi), max_distance])
