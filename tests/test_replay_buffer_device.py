import numpy as np
import torch

from ReplayBuffer import ReplayBuffer


def test_replay_buffer_respects_explicit_device():
    buffer = ReplayBuffer(3, 2, max_size=4, demo_max_size=4, device="cpu")
    buffer.add(
        np.zeros(3),
        np.ones(2),
        0.0,
        np.ones(3),
        0.0,
        demo=False,
    )
    tensors = buffer.sample(2, with_demo=True)
    assert all(tensor.device.type == "cpu" for tensor in tensors)


def test_replay_buffer_mps_sampling_matches_agent_device_when_available():
    if not torch.backends.mps.is_available():
        return
    buffer = ReplayBuffer(3, 2, max_size=4, demo_max_size=4, device="mps")
    buffer.add(
        np.zeros(3),
        np.ones(2),
        0.0,
        np.ones(3),
        0.0,
        demo=False,
    )
    tensors = buffer.sample(2, with_demo=True)
    assert all(tensor.device.type == "mps" for tensor in tensors)
