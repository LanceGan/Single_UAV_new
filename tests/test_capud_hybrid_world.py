import numpy as np

from World import World
from simulation_protocol import PROTOCOL


def _hybrid_world():
    return World(
        length=PROTOCOL.world_length,
        width=PROTOCOL.world_length,
        uav_num=1,
        dist_max=PROTOCOL.world_speed_max,
        delta_t=PROTOCOL.delta_t_s,
        t=PROTOCOL.horizon_steps,
        uav_h=PROTOCOL.uav_altitude_m / 100.0,
        data_size=300,
        data_sizes=PROTOCOL.payloads("low"),
        outage_max_s=PROTOCOL.outage_budget_s,
        state_outage_max_s=PROTOCOL.outage_budget_s,
        ini_loc=PROTOCOL.start_world,
        end_loc=PROTOCOL.end_world,
        users_name="results/datas/Users_8.txt",
        BS_loc=PROTOCOL.gbs_world,
        traverse_sequence=[1, 2, 7, 3, 4, 5, 6, 8],
        variant="baseline",
        a2g_blind=True,
        g2a_bs_control=True,
        outage_probability_threshold=PROTOCOL.outage_probability_threshold,
        qos_enforcement="continue",
        bandwidth_mhz=PROTOCOL.bandwidth_mhz,
        data_rate_in_mb=True,
        protocol_mode="final",
        acceptance_radius_override_m=PROTOCOL.acceptance_radius_m,
        arrival_mode="endpoint",
    )


def test_hybrid_world_tracks_bs_association_and_geometric_sector():
    world = _hybrid_world()
    state, _ = world.reset()

    assert world.state_dim == 11
    assert state.shape == (11,)
    bs_block = state[7:11]
    assert np.count_nonzero(bs_block) == 1
    initial_bs = int(world.current_g2a_bs)
    initial_sector = int(world.current_g2a_sector)
    assert int(np.argmax(bs_block)) == initial_bs
    assert world.g2a_selected_bs_counts[initial_bs] == 1
    assert world.g2a_selected_sector_counts[initial_sector] == 1

    next_bs = (initial_bs + 1) % 4
    assert world.select_g2a_bs(next_bs) is True
    assert world.current_g2a_bs == next_bs
    assert world.g2a_handover_count == 1
    assert world.g2a_selected_bs_counts[next_bs] == 1

    observed = world.observe(world.target_loc)
    assert int(np.argmax(observed[7:11])) == next_bs
    assert world.select_g2a_bs(next_bs) is False
    assert world.g2a_handover_count == 1

    action = np.asarray([10.0, 0.2], dtype=float)
    state, _, _, _, _ = world.step_inside(action, observed, 0)
    assert world.current_g2a_sector // 3 == next_bs
    assert int(np.argmax(state[7:11])) == next_bs
