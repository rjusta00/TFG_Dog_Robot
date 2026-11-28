"""MPC herding strategy inspired by Liu et al. (2026).

This package contains a standalone simulation implementation of the paper's
core algorithmic blocks: collective dynamics and nonlinear MPC.
"""

from .config import DynamicsConfig, MPCConfig, SimulationConfig
from .dynamics import SelfOrganizationRule, collective_velocity, step_herd
from .mpc import MPCController, RobotState, effective_omega_limit, step_robot_state

__all__ = [
    "DynamicsConfig",
    "MPCConfig",
    "MPCController",
    "RobotState",
    "SelfOrganizationRule",
    "SimulationConfig",
    "collective_velocity",
    "effective_omega_limit",
    "step_herd",
    "step_robot_state",
]
