"""Archived ICC distance-adaptive exploration shared by isolated experiments."""

from __future__ import annotations

import numpy as np


class ICCAdaptiveExploration:
    """Distance-aware adaptive exploration from the archived ICC trainer."""

    def __init__(
        self,
        *,
        initial_noise: float,
        min_noise: float,
        decay_rate: float = 0.9995,
        stagnation_threshold: int = 50,
        boost_factor: float = 1.5,
    ):
        if initial_noise < min_noise or min_noise <= 0.0:
            raise ValueError("exploration noise bounds are invalid")
        self.initial_noise = float(initial_noise)
        self.min_noise = float(min_noise)
        self.decay_rate = float(decay_rate)
        self.stagnation_threshold = int(stagnation_threshold)
        self.boost_factor = float(boost_factor)
        self.current_noise = self.initial_noise
        self.reward_history: list[float] = []
        self.stagnation_count = 0
        self.last_avg_reward = -float("inf")

    def noise_for_distance(self, distance_world: float) -> float:
        multiplier = min(3.0, 1.0 + 0.1 * float(distance_world))
        return float(
            min(3.0 * self.current_noise, self.current_noise * multiplier)
        )

    def get_noise(self) -> float:
        return float(self.current_noise)

    def update(self, episode_reward: float) -> None:
        self.reward_history.append(float(episode_reward))
        if len(self.reward_history) >= self.stagnation_threshold:
            current_avg = float(
                np.mean(self.reward_history[-self.stagnation_threshold :])
            )
            if current_avg <= self.last_avg_reward + 1e-3:
                self.stagnation_count += 1
                if self.stagnation_count >= 3:
                    self.current_noise = min(
                        self.initial_noise,
                        self.current_noise * self.boost_factor,
                    )
                    self.stagnation_count = 0
            else:
                self.stagnation_count = 0
            self.last_avg_reward = current_avg
        self.current_noise = max(
            self.min_noise,
            self.current_noise * self.decay_rate,
        )


def sample_final_action_noise(
    noise_scale: float,
    *,
    max_speed_mps: float,
    rng=None,
) -> np.ndarray:
    """Sample ``[speed_mps, heading_rad]`` noise with ICC-normalized scale."""
    generator = np.random if rng is None else rng
    scale = float(noise_scale)
    return np.asarray(
        generator.normal(
            0.0,
            [scale * float(max_speed_mps), scale],
            size=2,
        ),
        dtype=float,
    )


__all__ = [
    "ICCAdaptiveExploration",
    "sample_final_action_noise",
]
