"""Action selection helpers kept separate for deterministic regression tests."""

from __future__ import annotations


def demonstration_action(world, demonstration_actor, teacher):
    """Return a clean demonstration action without actor exploration noise.

    A* actions are already expressed in the policy action frame. MapGuide plans
    in absolute coordinates, so only that teacher needs the World conversion.
    """
    if teacher == "astar":
        return demonstration_actor.action()
    if teacher == "mapguide":
        return world.absolute_to_action(demonstration_actor.action())
    raise ValueError(f"unsupported demonstration teacher: {teacher!r}")


def training_world_step_distance(
    *,
    final_protocol,
    delta_t_s,
    legacy_speed_max,
    protocol_world_speed_max,
):
    """Return World units moved per slot without applying the final Δt twice."""
    if final_protocol:
        return float(protocol_world_speed_max)
    return float(delta_t_s * legacy_speed_max)
