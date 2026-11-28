from __future__ import annotations

from enum import Enum

import numpy as np

from .config import DynamicsConfig


VectorArray = np.ndarray
DEFAULT_NUMERICAL_EPSILON = 1e-6


class SelfOrganizationRule(str, Enum):
    """Self-organization rules discussed in the paper."""

    RANDOM = "ran"
    NEAREST_NEIGHBOR = "nn"
    HAMILTONIAN = "ha"
    LOCAL_CROWDED_HORIZON = "lch"
    NON_LOCAL_AGGREGATION = "nla"
    VICSEK = "vicsek"
    BOIDS = "boids"


def normalize_vectors(vectors: VectorArray, epsilon: float = DEFAULT_NUMERICAL_EPSILON) -> VectorArray:
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    return vectors / np.maximum(norms, epsilon)


def limit_vector_norms(
    vectors: VectorArray,
    max_norm: float,
    epsilon: float = DEFAULT_NUMERICAL_EPSILON,
) -> VectorArray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    scale = np.minimum(1.0, max_norm / np.maximum(norms, epsilon))
    return vectors * scale


def pairwise_offsets(positions: VectorArray) -> tuple[VectorArray, VectorArray]:
    offsets = positions[None, :, :] - positions[:, None, :]
    distances = np.linalg.norm(offsets, axis=2)
    return offsets, distances


def neighbor_masks(positions: VectorArray, radius: float) -> tuple[VectorArray, VectorArray, np.ndarray]:
    offsets, distances = pairwise_offsets(positions)
    mask = (distances <= radius) & (distances > 0.0)
    return offsets, distances, mask


def aggregation_direction(
    position: VectorArray,
    neighbor_positions: VectorArray,
    neighbor_velocities: VectorArray,
    neighbor_offsets: VectorArray,
    neighbor_distances: VectorArray,
    rule: SelfOrganizationRule,
    config: DynamicsConfig,
) -> VectorArray:
    """Compute one animal's unnormalized aggregation direction."""
    if rule == SelfOrganizationRule.NEAREST_NEIGHBOR:
        return neighbor_offsets[np.argmin(neighbor_distances)]

    if rule == SelfOrganizationRule.HAMILTONIAN:
        if len(neighbor_positions) == 1:
            return neighbor_offsets[0]
        nearest_two = np.argsort(neighbor_distances)[:2]
        return neighbor_positions[nearest_two].mean(axis=0) - position

    if rule == SelfOrganizationRule.LOCAL_CROWDED_HORIZON:
        weights = 1.0 / np.maximum(neighbor_distances, config.epsilon)
        return np.average(neighbor_positions, axis=0, weights=weights) - position

    if rule == SelfOrganizationRule.NON_LOCAL_AGGREGATION:
        weights = neighbor_distances / max(neighbor_distances.sum(), config.epsilon)
        return np.average(neighbor_positions, axis=0, weights=weights) - position

    if rule == SelfOrganizationRule.VICSEK:
        mean_velocity = neighbor_velocities.mean(axis=0)
        if np.linalg.norm(mean_velocity) < config.epsilon:
            return neighbor_positions.mean(axis=0) - position
        return mean_velocity

    if rule == SelfOrganizationRule.BOIDS:
        close = neighbor_distances < config.boids_separation_distance
        separation = np.zeros(2, dtype=float)
        if np.any(close):
            separation = -normalize_vectors(neighbor_offsets[close], config.epsilon).sum(axis=0)
        alignment = neighbor_velocities.mean(axis=0)
        cohesion = neighbor_positions.mean(axis=0) - position
        return (
            config.boids_w_separation * separation
            + config.boids_w_alignment * alignment
            + config.boids_w_cohesion * cohesion
        )

    raise ValueError(f"Unsupported self-organization rule: {rule}")


def aggregation_velocity(
    positions: VectorArray,
    velocities: VectorArray,
    rule: SelfOrganizationRule,
    config: DynamicsConfig,
    rng: np.random.Generator | None = None,
) -> VectorArray:
    offsets, distances, mask = neighbor_masks(positions, config.animal_sensing_radius)
    n = len(positions)
    result = np.zeros((n, 2), dtype=float)
    rng = rng or np.random.default_rng()

    if rule == SelfOrganizationRule.RANDOM:
        angles = rng.uniform(-np.pi, np.pi, size=n)
        return config.random_motion_strength * np.column_stack((np.cos(angles), np.sin(angles)))

    for i in range(n):
        neighbor_indices = np.flatnonzero(mask[i])
        if len(neighbor_indices) == 0:
            continue

        result[i] = aggregation_direction(
            position=positions[i],
            neighbor_positions=positions[neighbor_indices],
            neighbor_velocities=velocities[neighbor_indices],
            neighbor_offsets=offsets[i, neighbor_indices],
            neighbor_distances=distances[i, neighbor_indices],
            rule=rule,
            config=config,
        )

    return normalize_vectors(result, config.epsilon)


def obstacle_avoidance_velocity(
    positions: VectorArray,
    obstacles: VectorArray,
    config: DynamicsConfig,
) -> VectorArray:
    if obstacles.size == 0:
        return np.zeros_like(positions)

    offsets = positions[:, None, :] - obstacles[None, :, :]
    distances = np.linalg.norm(offsets, axis=2)
    local = distances <= config.animal_sensing_radius
    directions = offsets / np.maximum(distances[..., None], config.epsilon)
    return normalize_vectors((directions * local[..., None]).sum(axis=1), config.epsilon)


def robot_response_velocity(
    positions: VectorArray,
    robot_position: VectorArray,
    config: DynamicsConfig,
) -> VectorArray:
    result = np.zeros_like(positions, dtype=float)
    offsets_from_robot = positions - robot_position[None, :]
    distances = np.linalg.norm(offsets_from_robot, axis=1)
    threatened = distances <= config.robot_sensing_radius
    _, _, neighbor_mask = neighbor_masks(positions, config.animal_sensing_radius)
    flee = offsets_from_robot / np.maximum(distances[:, None], config.epsilon)
    flee *= np.exp(-config.flee_distance_sensitivity * distances**2)[:, None]

    neighbor_counts = neighbor_mask.sum(axis=1)
    local_centroids = neighbor_mask.astype(float) @ positions
    non_empty = neighbor_counts > 0
    local_centroids[non_empty] /= neighbor_counts[non_empty, None]
    cohesion = local_centroids - positions
    cohesion[~non_empty] = 0.0
    cohesion = normalize_vectors(cohesion, config.epsilon)

    result[threatened] = (
        config.w_flee * flee[threatened] + config.w_threat_cohesion * cohesion[threatened]
    )

    return normalize_vectors(result, config.epsilon)


def collective_velocity(
    positions: VectorArray,
    velocities: VectorArray,
    robot_position: VectorArray,
    obstacles: VectorArray,
    rule: SelfOrganizationRule,
    config: DynamicsConfig,
    rng: np.random.Generator | None = None,
) -> VectorArray:
    f_agg = aggregation_velocity(positions, velocities, rule, config, rng)
    f_obs = obstacle_avoidance_velocity(positions, obstacles, config)
    f_robot = robot_response_velocity(positions, robot_position, config)
    combined = (
        config.w_aggregation * f_agg
        + config.w_obstacle * f_obs
        + config.w_robot * f_robot
    )
    return limit_vector_norms(combined, config.animal_max_speed, config.epsilon)


def step_herd(
    positions: VectorArray,
    velocities: VectorArray,
    robot_position: VectorArray,
    obstacles: VectorArray,
    rule: SelfOrganizationRule,
    config: DynamicsConfig,
    dt: float,
    rng: np.random.Generator | None = None,
) -> tuple[VectorArray, VectorArray]:
    new_velocities = collective_velocity(
        positions=positions,
        velocities=velocities,
        robot_position=robot_position,
        obstacles=obstacles,
        rule=rule,
        config=config,
        rng=rng,
    )
    new_positions = positions + new_velocities * dt
    return new_positions, new_velocities
