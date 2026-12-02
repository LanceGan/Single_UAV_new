import numpy as np

from training_actions import demonstration_action, training_world_step_distance


class _DemoActor:
    def __init__(self, action):
        self._action = np.asarray(action, dtype=float)

    def action(self):
        return self._action


class _World:
    def __init__(self):
        self.calls = []

    def absolute_to_action(self, action):
        self.calls.append(np.asarray(action).copy())
        return np.asarray(action) + np.array([1.0, 2.0])


def test_mapguide_demonstration_is_noise_free_and_converted_once():
    world = _World()
    action = demonstration_action(
        world,
        _DemoActor([20.0, 0.25]),
        "mapguide",
    )

    np.testing.assert_allclose(action, [21.0, 2.25])
    assert len(world.calls) == 1
    np.testing.assert_allclose(world.calls[0], [20.0, 0.25])


def test_astar_demonstration_stays_in_policy_action_frame():
    world = _World()
    action = demonstration_action(
        world,
        _DemoActor([20.0, 0.25]),
        "astar",
    )

    np.testing.assert_allclose(action, [20.0, 0.25])
    assert world.calls == []


def test_unknown_demonstration_teacher_is_rejected():
    try:
        demonstration_action(_World(), _DemoActor([0.0, 0.0]), "unknown")
    except ValueError as error:
        assert "unsupported demonstration teacher" in str(error)
    else:
        raise AssertionError("unknown teacher must be rejected")


def test_final_protocol_world_distance_is_not_delta_scaled_twice():
    distance = training_world_step_distance(
        final_protocol=True,
        delta_t_s=0.1,
        legacy_speed_max=20.0 * 0.1 / 100.0,
        protocol_world_speed_max=20.0 * 0.1 / 100.0,
    )

    assert distance == 0.02


def test_legacy_world_distance_keeps_existing_scaling():
    distance = training_world_step_distance(
        final_protocol=False,
        delta_t_s=0.5,
        legacy_speed_max=0.5,
        protocol_world_speed_max=0.02,
    )

    assert distance == 0.25
