from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import DynamicsConfig, MPCConfig
from .dynamics import SelfOrganizationRule, step_herd

try:
    from scipy.optimize import minimize
except ImportError:  # pragma: no cover
    minimize = None


@dataclass(frozen=True)
class RobotState:
    x: float
    y: float
    theta: float
    v: float = 0.0
    omega: float = 0.0

    @property
    def position(self) -> np.ndarray:
        return np.array([self.x, self.y], dtype=float)

    def as_array(self) -> np.ndarray:
        return np.array([self.x, self.y, self.theta, self.v, self.omega], dtype=float)

    @classmethod
    def from_array(cls, state: np.ndarray) -> "RobotState":
        return cls(float(state[0]), float(state[1]), float(state[2]), float(state[3]), float(state[4]))


def effective_omega_limit(config: MPCConfig) -> float:
    """Return the angular-rate limit imposed by both robot and steering bounds."""
    steering_limit = config.max_speed / config.wheelbase * np.tan(config.max_steering_angle)
    return min(config.max_omega, steering_limit)


def step_robot_state(state: np.ndarray, control: np.ndarray, dt: float) -> np.ndarray:
    """Advance the robot's kinematic state by one time step."""
    v, omega = control
    return np.array(
        [
            state[0] + v * np.cos(state[2]) * dt,
            state[1] + v * np.sin(state[2]) * dt,
            state[2] + omega * dt,
            v,
            omega,
        ],
        dtype=float,
    )


class MPCController:
    """Nonlinear MPC solved with SLSQP, matching Eq. (16)-(20)."""

    def __init__(
        self,
        mpc_config: MPCConfig,
        dynamics_config: DynamicsConfig,
        rule: SelfOrganizationRule,
    ):
        self.mpc_config = mpc_config
        self.dynamics_config = dynamics_config
        self.rule = rule
        self.previous_solution: np.ndarray | None = None

    def step_robot_state(
        self,
        state: np.ndarray,
        control: np.ndarray,
        dt: float | None = None,
    ) -> np.ndarray:
        dt = self.mpc_config.dt if dt is None else dt
        return step_robot_state(state, control, dt)

    def rollout_robot(self, initial_state: RobotState, controls: np.ndarray) -> np.ndarray:
        state = initial_state.as_array()
        states = []
        for control in controls.reshape(-1, 2):
            state = self.step_robot_state(state, control)
            states.append(state.copy())
        return np.asarray(states)

    def visible_obstacles(self, robot_position: np.ndarray, obstacles: np.ndarray) -> np.ndarray:
        if obstacles.size == 0:
            return obstacles.reshape(0, 2)
        distances = np.linalg.norm(obstacles - robot_position[None, :], axis=1)
        return obstacles[distances <= self.mpc_config.obstacle_sensing_radius]

    def rollout_prediction(
        self,
        robot_state: RobotState,
        herd_positions: np.ndarray,
        herd_velocities: np.ndarray,
        controls: np.ndarray,
        obstacles: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Predict robot positions and herd centroids for a control sequence."""
        robot = robot_state.as_array()
        positions = herd_positions.copy()
        velocities = herd_velocities.copy()
        robot_states = []
        herd_centroids = []

        for control in controls:
            robot = self.step_robot_state(robot, control)
            positions, velocities = step_herd(
                positions=positions,
                velocities=velocities,
                robot_position=robot[:2],
                obstacles=obstacles,
                rule=self.rule,
                config=self.dynamics_config,
                dt=self.mpc_config.dt,
            )
            robot_states.append(robot.copy())
            herd_centroids.append(positions.mean(axis=0))

        return np.asarray(robot_states), np.asarray(herd_centroids)

    def obstacle_cost(self, robot_positions: np.ndarray, obstacles: np.ndarray) -> float:
        total = 0.0
        for robot_position in robot_positions:
            visible_obstacles = self.visible_obstacles(robot_position, obstacles)
            if visible_obstacles.size:
                distances = np.linalg.norm(visible_obstacles - robot_position[None, :], axis=1)
                total += float(np.sum(1.0 / (distances**2 + self.mpc_config.obstacle_cost_epsilon)))
        return total

    def cost(
        self,
        flat_controls: np.ndarray,
        robot_state: RobotState,
        herd_positions: np.ndarray,
        herd_velocities: np.ndarray,
        target: np.ndarray,
        obstacles: np.ndarray,
        driving_point: np.ndarray,
    ) -> float:
        controls = flat_controls.reshape(-1, 2)
        robot_states, herd_centroids = self.rollout_prediction(
            robot_state=robot_state,
            herd_positions=herd_positions,
            herd_velocities=herd_velocities,
            controls=controls,
            obstacles=obstacles,
        )
        robot_positions = robot_states[:, :2]
        total_driving = float(np.sum((robot_positions - driving_point) ** 2))
        total_centroid = float(np.sum((herd_centroids - target) ** 2))
        total_obstacle = self.obstacle_cost(robot_positions, obstacles)
        total_energy = float(np.sum(controls * controls))

        return (
            self.mpc_config.w_driving_point * total_driving
            + self.mpc_config.w_centroid_target * total_centroid
            + self.mpc_config.w_obstacle * total_obstacle
            + self.mpc_config.w_energy * total_energy
        )

    def bounds(self) -> list[tuple[float, float]]:
        omega_limit = effective_omega_limit(self.mpc_config)
        return [
            (self.mpc_config.min_speed, self.mpc_config.max_speed),
            (-omega_limit, omega_limit),
        ] * self.mpc_config.horizon

    def control_rate_limits(self) -> np.ndarray:
        return np.array(
            [
                self.mpc_config.max_acceleration * self.mpc_config.dt,
                self.mpc_config.max_angular_acceleration * self.mpc_config.dt,
            ],
            dtype=float,
        )

    def rate_constraints(self, previous_control: np.ndarray) -> list[dict]:
        constraints = []

        def rate_margin(flat: np.ndarray, step: int, component: int, limit: float) -> float:
            controls = flat.reshape(-1, 2)
            reference = previous_control[component] if step == 0 else controls[step - 1, component]
            return limit - abs(controls[step, component] - reference)

        for k in range(self.mpc_config.horizon):
            for component, max_delta in enumerate(self.control_rate_limits()):
                constraints.append(
                    {
                        "type": "ineq",
                        "fun": lambda flat, step=k, c=component, limit=max_delta: rate_margin(flat, step, c, limit),
                    }
                )
        return constraints

    def initial_guess(self, robot_state: RobotState) -> np.ndarray:
        if self.previous_solution is not None:
            previous_controls = self.previous_solution.reshape(-1, 2)
            return np.vstack((previous_controls[1:], previous_controls[-1:])).ravel()

        guess = np.tile(
            np.array([max(robot_state.v, self.mpc_config.fallback_min_speed), robot_state.omega], dtype=float),
            self.mpc_config.horizon,
        )
        lower_bounds, upper_bounds = np.asarray(self.bounds(), dtype=float).T
        return np.clip(guess, lower_bounds, upper_bounds)

    def limit_control(self, control: np.ndarray, previous_control: np.ndarray) -> np.ndarray:
        """Apply the optimizer's bounds and one-step rate limits to a control."""
        speed_low, speed_high = self.bounds()[0]
        omega_low, omega_high = self.bounds()[1]
        bounded = np.clip(control, (speed_low, omega_low), (speed_high, omega_high))
        max_change = self.control_rate_limits()
        return previous_control + np.clip(bounded - previous_control, -max_change, max_change)

    def fallback_control(self, robot_state: RobotState, driving_point: np.ndarray) -> np.ndarray:
        delta = driving_point - robot_state.position
        desired_theta = np.arctan2(delta[1], delta[0])
        angle_error = np.arctan2(np.sin(desired_theta - robot_state.theta), np.cos(desired_theta - robot_state.theta))
        speed = min(self.mpc_config.max_speed, max(self.mpc_config.fallback_min_speed, np.linalg.norm(delta)))
        omega = self.mpc_config.fallback_heading_gain * angle_error
        previous_control = np.array([robot_state.v, robot_state.omega], dtype=float)
        return self.limit_control(np.array([speed, omega], dtype=float), previous_control)

    def solve(
        self,
        robot_state: RobotState,
        herd_positions: np.ndarray,
        herd_velocities: np.ndarray,
        target: np.ndarray,
        obstacles: np.ndarray,
        driving_point: np.ndarray,
    ) -> tuple[np.ndarray, bool, float]:
        if minimize is None:
            return self.fallback_control(robot_state, driving_point), False, float("nan")

        previous_control = np.array([robot_state.v, robot_state.omega], dtype=float)
        result = minimize(
            fun=self.cost,
            x0=self.initial_guess(robot_state),
            args=(robot_state, herd_positions, herd_velocities, target, obstacles, driving_point),
            method="SLSQP",
            bounds=self.bounds(),
            constraints=self.rate_constraints(previous_control),
            options={"maxiter": self.mpc_config.max_iterations, "ftol": self.mpc_config.solver_ftol, "disp": False},
        )

        if result.success:
            self.previous_solution = result.x.copy()
            return result.x.reshape(-1, 2)[0], True, float(result.fun)

        control = self.fallback_control(robot_state, driving_point)
        return control, False, float(result.fun) if np.isfinite(result.fun) else float("nan")
