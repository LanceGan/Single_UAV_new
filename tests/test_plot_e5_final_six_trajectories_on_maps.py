import plot_e5_final_six_trajectories_on_maps as plots


def test_map_background_matrix_covers_six_methods_and_two_maps():
    assert len(plots.METHOD_IDS) == 6
    assert [item[0] for item in plots.BACKGROUNDS] == ["g2a", "a2g"]


def test_map_labels_are_explicit():
    labels = {item[0]: item[1] for item in plots.BACKGROUNDS}
    assert labels == {
        "g2a": "G2A coverage probability",
        "a2g": "A2G mean SNR (dB)",
    }
