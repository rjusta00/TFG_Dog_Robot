from __future__ import annotations

from dataclasses import dataclass
from math import isfinite, pi
from numbers import Integral, Real


def require_finite(name: str, value: float | int) -> None:
    if isinstance(value, bool) or not isinstance(value, Real) or not isfinite(value):
        raise ValueError(f"{name} must be a finite real number, got {value!r}.")


def require_positive(name: str, value: float | int) -> None:
    require_finite(name, value)
    if value <= 0.0:
        raise ValueError(f"{name} must be positive, got {value}.")


def require_non_negative(name: str, value: float | int) -> None:
    require_finite(name, value)
    if value < 0.0:
        raise ValueError(f"{name} must be non-negative, got {value}.")


def require_positive_integer(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
        raise ValueError(f"{name} must be a positive integer, got {value!r}.")


def require_non_negative_integer(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 0:
        raise ValueError(f"{name} must be a non-negative integer, got {value!r}.")


@dataclass(frozen=True)
class DynamicsConfig:
    """Parameters for the collective motion model in Eq. (2)-(4)."""

    animal_sensing_radius: float = 8.0
    robot_sensing_radius: float = 30.0
    animal_max_speed: float = 2.0
    w_aggregation: float = 0.5
    w_obstacle: float = 0.0
    w_robot: float = 0.5
    w_flee: float = 0.65
    w_threat_cohesion: float = 0.35
    flee_distance_sensitivity: float = 0.015
    boids_separation_distance: float = 2.0
    boids_w_separation: float = 0.20
    boids_w_alignment: float = 0.40
    boids_w_cohesion: float = 0.40
    random_motion_strength: float = 0.35
    epsilon: float = 1e-6

    def __post_init__(self) -> None:
        for name, value in (
            ("w_aggregation", self.w_aggregation),
            ("w_obstacle", self.w_obstacle),
            ("w_robot", self.w_robot),
            ("w_flee", self.w_flee),
            ("w_threat_cohesion", self.w_threat_cohesion),
            ("flee_distance_sensitivity", self.flee_distance_sensitivity),
            ("boids_w_separation", self.boids_w_separation),
            ("boids_w_alignment", self.boids_w_alignment),
            ("boids_w_cohesion", self.boids_w_cohesion),
        ):
            require_finite(name, value)
        for name, value in (
            ("animal_sensing_radius", self.animal_sensing_radius),
            ("robot_sensing_radius", self.robot_sensing_radius),
            ("animal_max_speed", self.animal_max_speed),
            ("boids_separation_distance", self.boids_separation_distance),
            ("random_motion_strength", self.random_motion_strength),
        ):
            require_non_negative(name, value)
        require_positive("epsilon", self.epsilon)


@dataclass(frozen=True)
class MPCConfig:
    """Nonlinear MPC parameters for Eq. (16)-(18)."""

    horizon: int = 10
    dt: float = 0.2
    wheelbase: float = 1.4
    min_speed: float = 0.0
    max_speed: float = 8.0
    max_omega: float = 2.0
    max_steering_angle: float = 0.5235987756
    max_acceleration: float = 4.0
    max_angular_acceleration: float = 3.0
    w_driving_point: float = 0.6
    w_centroid_target: float = 0.3
    w_obstacle: float = 0.0
    w_energy: float = 0.1
    obstacle_sensing_radius: float = 25.0
    obstacle_cost_epsilon: float = 0.5
    max_iterations: int = 80
    solver_ftol: float = 1e-4
    fallback_min_speed: float = 0.3
    fallback_heading_gain: float = 2.0

    def __post_init__(self) -> None:
        for name, value in (
            ("min_speed", self.min_speed),
            ("w_driving_point", self.w_driving_point),
            ("w_centroid_target", self.w_centroid_target),
            ("w_obstacle", self.w_obstacle),
            ("w_energy", self.w_energy),
        ):
            require_finite(name, value)
        require_positive_integer("horizon", self.horizon)
        require_positive_integer("max_iterations", self.max_iterations)
        for name, value in (
            ("dt", self.dt),
            ("wheelbase", self.wheelbase),
            ("max_speed", self.max_speed),
            ("max_omega", self.max_omega),
            ("max_steering_angle", self.max_steering_angle),
            ("max_acceleration", self.max_acceleration),
            ("max_angular_acceleration", self.max_angular_acceleration),
            ("obstacle_cost_epsilon", self.obstacle_cost_epsilon),
            ("solver_ftol", self.solver_ftol),
            ("fallback_heading_gain", self.fallback_heading_gain),
        ):
            require_positive(name, value)
        require_non_negative("obstacle_sensing_radius", self.obstacle_sensing_radius)
        require_non_negative("fallback_min_speed", self.fallback_min_speed)
        if self.min_speed > self.max_speed:
            raise ValueError("min_speed must not exceed max_speed.")


@dataclass(frozen=True)
class SimulationConfig:
    """Default simulation setup from the paper's Section 3.1.1."""

    herd_size: int = 50
    max_steps: int = 600
    initial_region_size: float = 12.0
    target_distance: float = 34.0
    target_radius: float = 5.0
    random_seed: int = 7
    dynamics_seed_offset: int = 1
    driving_point_offset: float = 8.0
    initial_robot_x: float = -12.0
    initial_robot_y: float = -12.0
    initial_robot_heading: float = pi / 4.0

    def __post_init__(self) -> None:
        require_positive_integer("herd_size", self.herd_size)
        require_positive_integer("max_steps", self.max_steps)
        require_non_negative_integer("random_seed", self.random_seed)
        require_non_negative_integer("dynamics_seed_offset", self.dynamics_seed_offset)
        for name, value in (
            ("initial_robot_x", self.initial_robot_x),
            ("initial_robot_y", self.initial_robot_y),
            ("initial_robot_heading", self.initial_robot_heading),
        ):
            require_finite(name, value)
        for name, value in (
            ("initial_region_size", self.initial_region_size),
            ("target_distance", self.target_distance),
            ("target_radius", self.target_radius),
            ("driving_point_offset", self.driving_point_offset),
        ):
            require_positive(name, value)
