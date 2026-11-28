from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from .config import DynamicsConfig, MPCConfig, SimulationConfig
from .dynamics import SelfOrganizationRule, step_herd
from .mpc import MPCController, RobotState


NORMALIZATION_EPSILON = 1e-6


def initialize_herd(config: SimulationConfig) -> tuple[np.ndarray, np.ndarray, np.ndarray, RobotState]:
    rng = np.random.default_rng(config.random_seed)
    half = config.initial_region_size / 2.0
    positions = rng.uniform(-half, half, size=(config.herd_size, 2))
    velocities = np.zeros_like(positions)
    target = np.array([config.target_distance / np.sqrt(2.0), config.target_distance / np.sqrt(2.0)])
    robot_state = RobotState(
        x=config.initial_robot_x,
        y=config.initial_robot_y,
        theta=config.initial_robot_heading,
    )
    return positions, velocities, target, robot_state


def coverage_rate(positions: np.ndarray, target: np.ndarray, radius: float) -> float:
    distances = np.linalg.norm(positions - target[None, :], axis=1)
    return float(np.mean(distances <= radius))


def collective_dispersion(positions: np.ndarray) -> float:
    centroid = positions.mean(axis=0)
    return float(np.mean(np.linalg.norm(positions - centroid[None, :], axis=1)))


def rear_driving_point(positions: np.ndarray, target: np.ndarray, offset: float) -> np.ndarray:
    centroid = positions.mean(axis=0)
    direction = centroid - target
    return centroid + offset * direction / max(np.linalg.norm(direction), NORMALIZATION_EPSILON)


def simulation_row(
    step: int,
    robot_state: RobotState,
    control: np.ndarray,
    centroid: np.ndarray,
    target: np.ndarray,
    driving_point: np.ndarray,
    coverage: float,
    dispersion: float,
    optimizer_success: bool,
    optimizer_cost: float,
) -> dict[str, float | int]:
    return {
        "step": step,
        "robot_x": robot_state.x,
        "robot_y": robot_state.y,
        "robot_theta": robot_state.theta,
        "control_v": control[0],
        "control_omega": control[1],
        "centroid_x": centroid[0],
        "centroid_y": centroid[1],
        "target_x": target[0],
        "target_y": target[1],
        "driving_point_x": driving_point[0],
        "driving_point_y": driving_point[1],
        "coverage_rate": coverage,
        "collective_dispersion": dispersion,
        "optimizer_success": int(optimizer_success),
        "optimizer_cost": optimizer_cost,
    }


def write_simulation_csv(rows: list[dict[str, float | int]], output_csv: Path) -> None:
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return

    with output_csv.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def simulation_metrics(
    positions: np.ndarray,
    target: np.ndarray,
    target_radius: float,
    steps: int,
    robot_distance: float,
    herd_distance: np.ndarray,
) -> dict[str, float]:
    coverage = coverage_rate(positions, target, target_radius)
    return {
        "success": float(coverage >= 1.0),
        "coverage_rate": coverage,
        "completion_steps": float(steps),
        "robot_travel_distance": robot_distance,
        "herd_average_travel_distance": float(np.mean(herd_distance)),
        "collective_dispersion": collective_dispersion(positions),
    }


def run_simulation(
    simulation_config: SimulationConfig,
    dynamics_config: DynamicsConfig,
    mpc_config: MPCConfig,
    rule: SelfOrganizationRule,
    obstacles: np.ndarray,
    output_csv: Path | None = None,
) -> dict[str, float]:
    rng = np.random.default_rng(simulation_config.random_seed + simulation_config.dynamics_seed_offset)
    positions, velocities, target, robot_state = initialize_herd(simulation_config)
    controller = MPCController(mpc_config, dynamics_config, rule)
    robot_distance = 0.0
    herd_distance = np.zeros(simulation_config.herd_size, dtype=float)
    rows = []

    for step in range(simulation_config.max_steps):
        centroid = positions.mean(axis=0)
        driving_point = rear_driving_point(positions, target, simulation_config.driving_point_offset)
        control, optimizer_success, optimizer_cost = controller.solve(
            robot_state, positions, velocities, target, obstacles, driving_point
        )
        previous_robot_position = robot_state.position
        new_robot_array = controller.step_robot_state(robot_state.as_array(), control)
        robot_state = RobotState.from_array(new_robot_array)
        robot_distance += float(np.linalg.norm(robot_state.position - previous_robot_position))

        previous_positions = positions.copy()
        positions, velocities = step_herd(
            positions=positions,
            velocities=velocities,
            robot_position=robot_state.position,
            obstacles=obstacles,
            rule=rule,
            config=dynamics_config,
            dt=mpc_config.dt,
            rng=rng,
        )
        herd_distance += np.linalg.norm(positions - previous_positions, axis=1)

        current_coverage = coverage_rate(positions, target, simulation_config.target_radius)
        rows.append(
            simulation_row(
                step=step,
                robot_state=robot_state,
                control=control,
                centroid=positions.mean(axis=0),
                target=target,
                driving_point=driving_point,
                coverage=current_coverage,
                dispersion=collective_dispersion(positions),
                optimizer_success=optimizer_success,
                optimizer_cost=optimizer_cost,
            )
        )

        if current_coverage >= 1.0:
            break

    if output_csv is not None:
        write_simulation_csv(rows, output_csv)

    return simulation_metrics(
        positions=positions,
        target=target,
        target_radius=simulation_config.target_radius,
        steps=len(rows),
        robot_distance=robot_distance,
        herd_distance=herd_distance,
    )


def parse_obstacles(values: list[str]) -> np.ndarray:
    obstacles = []
    for value in values:
        x_text, y_text = value.split(",", maxsplit=1)
        obstacles.append((float(x_text), float(y_text)))
    return np.asarray(obstacles, dtype=float).reshape(-1, 2)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run the MPC herding simulation.")
    parser.add_argument("--herd-size", type=int, default=50)
    parser.add_argument("--max-steps", type=int, default=600)
    parser.add_argument("--rule", choices=[rule.value for rule in SelfOrganizationRule], default=SelfOrganizationRule.BOIDS.value)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--horizon", type=int, default=10)
    parser.add_argument("--target-radius", type=float, default=5.0)
    parser.add_argument("--obstacle", action="append", default=[], help="Obstacle as x,y. Can be repeated.")
    parser.add_argument("--output-csv", type=Path, default=None)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    simulation_config = SimulationConfig(
        herd_size=args.herd_size,
        max_steps=args.max_steps,
        target_radius=args.target_radius,
        random_seed=args.seed,
    )
    dynamics_config = DynamicsConfig(w_obstacle=0.1 if args.obstacle else 0.0)
    mpc_config = MPCConfig(horizon=args.horizon, w_obstacle=0.05 if args.obstacle else 0.0)
    metrics = run_simulation(
        simulation_config=simulation_config,
        dynamics_config=dynamics_config,
        mpc_config=mpc_config,
        rule=SelfOrganizationRule(args.rule),
        obstacles=parse_obstacles(args.obstacle),
        output_csv=args.output_csv,
    )
    for key, value in metrics.items():
        print(f"{key}: {value:.4f}")


if __name__ == "__main__":
    main()
