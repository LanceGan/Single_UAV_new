"""V15 formal protocol with faster 0.5 s / 2000-step discretization."""

from simulation_protocol_v15_config import OVERRIDES as V15_OVERRIDES


PROTOCOL_VERSION = "paper-final-v15-formal-halfstep-0p5s-2000step-v1"

OVERRIDES = {
    **V15_OVERRIDES,
    "version": PROTOCOL_VERSION,
    "delta_t_s": 0.5,
    "horizon_steps": 2000,
}
