import pytest

from reward_curriculum import ThreeStageFeasibilityCurriculum


def test_three_stage_curriculum_boundaries_for_100_episodes():
    curriculum = ThreeStageFeasibilityCurriculum(100)

    first = curriculum.state_for_episode(1)
    last_stage1 = curriculum.state_for_episode(30)
    first_stage2 = curriculum.state_for_episode(31)
    last_stage2 = curriculum.state_for_episode(60)
    first_stage3 = curriculum.state_for_episode(61)

    assert (first.stage, last_stage1.stage) == (1, 1)
    assert first.delay_weight == 0.0
    assert first.qos_weight == 0.0
    assert first.stall_penalty_s == pytest.approx(0.5)
    assert first.boundary_event_penalty_s == pytest.approx(5.0)

    assert (first_stage2.stage, last_stage2.stage) == (2, 2)
    assert first_stage2.delay_weight == pytest.approx(1.0 / 30.0)
    assert last_stage2.delay_weight == pytest.approx(1.0)
    assert last_stage2.qos_weight == pytest.approx(1.0)
    assert last_stage2.stall_penalty_s == pytest.approx(0.0)

    assert first_stage3.stage == 3
    assert first_stage3.delay_weight == pytest.approx(1.0)
    assert first_stage3.qos_weight == pytest.approx(1.0)
    assert first_stage3.stall_penalty_s == pytest.approx(0.0)
    assert first_stage3.boundary_event_penalty_s == pytest.approx(0.0)


def test_three_stage_curriculum_records_fixed_protocol_fields():
    schedule = ThreeStageFeasibilityCurriculum(100).schedule()

    assert schedule["stage1_episodes"] == [1, 30]
    assert schedule["stage2_episodes"] == [31, 60]
    assert schedule["stage3_episodes"] == [61, 100]
    assert "QoS budget" in schedule["fixed_protocol_fields"]
    assert "exact paper reward" in schedule["stage3"]


@pytest.mark.parametrize(
    ("stage1_fraction", "stage2_fraction"),
    [(0.0, 0.3), (0.3, 0.0), (0.7, 0.3), (0.6, 0.5)],
)
def test_three_stage_curriculum_rejects_invalid_fractions(
    stage1_fraction, stage2_fraction
):
    with pytest.raises(ValueError, match="stage fractions|below 1|positive"):
        ThreeStageFeasibilityCurriculum(
            100,
            stage1_fraction=stage1_fraction,
            stage2_fraction=stage2_fraction,
        )
