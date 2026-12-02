"""Deterministic reward curricula for feasibility-first policy training."""

from dataclasses import dataclass


CURRICULUM_KINDS = ("none", "feasibility_three_stage")


@dataclass(frozen=True)
class RewardCurriculumState:
    episode: int
    stage: int
    stage_episode: int
    stage_length: int
    stage_progress: float
    delay_weight: float
    qos_weight: float
    stall_penalty_s: float
    boundary_event_penalty_s: float

    def as_dict(self):
        return {
            "episode": self.episode,
            "stage": self.stage,
            "stage_episode": self.stage_episode,
            "stage_length": self.stage_length,
            "stage_progress": self.stage_progress,
            "delay_weight": self.delay_weight,
            "qos_weight": self.qos_weight,
            "stall_penalty_s": self.stall_penalty_s,
            "boundary_event_penalty_s": self.boundary_event_penalty_s,
        }


class ThreeStageFeasibilityCurriculum:
    """Move from navigation feasibility to the exact T+tau objective.

    Physical dynamics, arrival checks, upload mechanics and the QoS budget are
    never changed.  Only reward emphasis changes across the three stages.
    """

    stage1_stall_penalty_s = 0.5
    stage1_boundary_event_penalty_s = 5.0

    def __init__(
        self,
        total_episodes,
        stage1_fraction=0.3,
        stage2_fraction=0.3,
    ):
        total_episodes = int(total_episodes)
        stage1_fraction = float(stage1_fraction)
        stage2_fraction = float(stage2_fraction)
        if total_episodes < 3:
            raise ValueError("three-stage curriculum requires at least 3 episodes")
        if stage1_fraction <= 0.0 or stage2_fraction <= 0.0:
            raise ValueError("stage fractions must be positive")
        if stage1_fraction + stage2_fraction >= 1.0:
            raise ValueError("stage1_fraction + stage2_fraction must be below 1")
        self.total_episodes = total_episodes
        self.stage1_fraction = stage1_fraction
        self.stage2_fraction = stage2_fraction
        self.stage1_end = max(1, int(round(total_episodes * stage1_fraction)))
        self.stage2_end = max(
            self.stage1_end + 1,
            int(round(total_episodes * (stage1_fraction + stage2_fraction))),
        )
        self.stage2_end = min(self.stage2_end, total_episodes - 1)

    def state_for_episode(self, episode):
        episode = int(episode)
        if not 1 <= episode <= self.total_episodes:
            raise ValueError("episode is outside the curriculum")

        if episode <= self.stage1_end:
            stage = 1
            start = 1
            end = self.stage1_end
            progress = (episode - start + 1) / float(end - start + 1)
            delay_weight = 0.0
            qos_weight = 0.0
            stall_penalty_s = self.stage1_stall_penalty_s
            boundary_event_penalty_s = self.stage1_boundary_event_penalty_s
        elif episode <= self.stage2_end:
            stage = 2
            start = self.stage1_end + 1
            end = self.stage2_end
            progress = (episode - start + 1) / float(end - start + 1)
            delay_weight = progress
            qos_weight = progress
            stall_penalty_s = self.stage1_stall_penalty_s * (1.0 - progress)
            boundary_event_penalty_s = (
                self.stage1_boundary_event_penalty_s * (1.0 - progress)
            )
        else:
            stage = 3
            start = self.stage2_end + 1
            end = self.total_episodes
            progress = (episode - start + 1) / float(end - start + 1)
            delay_weight = 1.0
            qos_weight = 1.0
            stall_penalty_s = 0.0
            boundary_event_penalty_s = 0.0

        return RewardCurriculumState(
            episode=episode,
            stage=stage,
            stage_episode=episode - start + 1,
            stage_length=end - start + 1,
            stage_progress=progress,
            delay_weight=delay_weight,
            qos_weight=qos_weight,
            stall_penalty_s=stall_penalty_s,
            boundary_event_penalty_s=boundary_event_penalty_s,
        )

    def schedule(self):
        return {
            "kind": "feasibility_three_stage",
            "total_episodes": self.total_episodes,
            "stage1_fraction": self.stage1_fraction,
            "stage2_fraction": self.stage2_fraction,
            "stage1_episodes": [1, self.stage1_end],
            "stage2_episodes": [self.stage1_end + 1, self.stage2_end],
            "stage3_episodes": [self.stage2_end + 1, self.total_episodes],
            "fixed_protocol_fields": (
                "dynamics, arrival predicate, acceptance radius, upload mechanics, "
                "action space and QoS budget"
            ),
            "stage1": (
                "navigation feasibility: enable progress and milestone rewards, "
                "add stall/boundary penalties, delay_weight=0, qos_weight=0"
            ),
            "stage2": (
                "transmission and QoS transition: linearly enable delay and QoS "
                "weights while retiring stall/boundary shaping"
            ),
            "stage3": "exact paper reward with delay_weight=1 and qos_weight=1",
        }


def build_curriculum(kind, total_episodes, stage1_fraction=0.3, stage2_fraction=0.3):
    if kind not in CURRICULUM_KINDS:
        raise ValueError(f"unsupported curriculum: {kind!r}")
    if kind == "none":
        return None
    return ThreeStageFeasibilityCurriculum(
        total_episodes,
        stage1_fraction=stage1_fraction,
        stage2_fraction=stage2_fraction,
    )
