from __future__ import annotations

import argparse
import math

import numpy as np

from .mpc import RobotState


MIN_BOX_EXTENT = 1.0
NUMERICAL_EPSILON = 1e-6
MAX_GUIDANCE_SMOOTHING = 0.99
GOLDEN_ANGLE_FACTOR = math.pi * (3.0 - math.sqrt(5.0))
REAR_FALLBACK_DIRECTION = np.array([0.0, 1.0], dtype=float)


def box_center(box: tuple[float, float, float, float]) -> np.ndarray:
    x1, y1, x2, y2 = box
    return np.array([(x1 + x2) * 0.5, (y1 + y2) * 0.5], dtype=float)


def extract_candidates(result, class_id: int) -> list[dict]:
    """Return detector candidates for one class in a rendering-independent format."""
    if result.boxes is None or len(result.boxes) == 0:
        return []

    boxes = result.boxes.xyxy.cpu().numpy()
    class_ids = result.boxes.cls.cpu().numpy().astype(int)
    confidences = result.boxes.conf.cpu().numpy()
    track_ids = None if result.boxes.id is None else result.boxes.id.cpu().numpy().astype(int)
    candidates: list[dict] = []
    for index, raw_box in enumerate(boxes):
        if int(class_ids[index]) != class_id:
            continue
        x1, y1, x2, y2 = raw_box.tolist()
        width = max(MIN_BOX_EXTENT, x2 - x1)
        height = max(MIN_BOX_EXTENT, y2 - y1)
        box = (float(x1), float(y1), float(x2), float(y2))
        candidates.append(
            {
                "box": box,
                "center": box_center(box),
                "confidence": float(confidences[index]),
                "track_id": None if track_ids is None else int(track_ids[index]),
                "area": width * height,
            }
        )
    return candidates


def select_tracked_candidate(candidates: list[dict], active_track_id: int | None) -> dict | None:
    if not candidates:
        return None
    if active_track_id is not None:
        for candidate in candidates:
            if candidate["track_id"] == active_track_id:
                return candidate
    return max(candidates, key=lambda candidate: candidate["area"])


def build_ellipse_particles(
    box: tuple[float, float, float, float],
    count: int,
    previous_center: np.ndarray | None,
    previous_axes: np.ndarray | None,
    dt: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Represent a detected flock ellipse with deterministic synthetic particles."""
    center = box_center(box)
    x1, y1, x2, y2 = box
    axes = np.array(
        [max(MIN_BOX_EXTENT, (x2 - x1) * 0.5), max(MIN_BOX_EXTENT, (y2 - y1) * 0.5)],
        dtype=float,
    )
    indices = np.arange(count, dtype=float)
    angles = indices * GOLDEN_ANGLE_FACTOR
    radii = np.sqrt((indices + 0.5) / count)
    local = np.column_stack((np.cos(angles), np.sin(angles))) * radii[:, None]
    positions = center[None, :] + local * axes[None, :]

    if previous_center is None:
        center_velocity = np.zeros(2, dtype=float)
        axis_velocity = np.zeros(2, dtype=float)
    else:
        center_velocity = (center - previous_center) / max(dt, NUMERICAL_EPSILON)
        axis_velocity = (
            (axes - previous_axes) / max(dt, NUMERICAL_EPSILON)
            if previous_axes is not None
            else np.zeros(2, dtype=float)
        )

    velocities = center_velocity[None, :] + local * axis_velocity[None, :]
    return positions, velocities, center, axes


def target_from_args(args: argparse.Namespace, width: int, height: int) -> np.ndarray:
    if args.target is not None:
        x_text, y_text = args.target.split(",", maxsplit=1)
        return np.array([float(x_text), float(y_text)], dtype=float)
    if args.target_x is not None and args.target_y is not None:
        return np.array([float(args.target_x), float(args.target_y)], dtype=float)
    if args.target_x is not None or args.target_y is not None:
        raise ValueError("Use both --target-x and --target-y, or use --target x,y.")
    margin = float(args.target_margin)
    return np.array([width - margin, margin], dtype=float)


def initial_robot_state(
    first_flock_box: tuple[float, float, float, float],
    target: np.ndarray,
    width: int,
    height: int,
    offset_scale: float,
    robot_start: str | None = None,
) -> RobotState:
    center = box_center(first_flock_box)
    if robot_start is not None:
        x_text, y_text = robot_start.split(",", maxsplit=1)
        position = np.array([float(x_text), float(y_text)], dtype=float)
        if not (0 <= position[0] < width and 0 <= position[1] < height):
            raise ValueError(f"--robot-start must be inside the video frame (0 <= x < {width}, 0 <= y < {height}).")
        heading = math.atan2(center[1] - position[1], center[0] - position[0])
        return RobotState(float(position[0]), float(position[1]), heading)

    rear = center - target
    rear_norm = np.linalg.norm(rear)
    rear = REAR_FALLBACK_DIRECTION if rear_norm < NUMERICAL_EPSILON else rear / rear_norm
    x1, y1, x2, y2 = first_flock_box
    position = center + rear * max(x2 - x1, y2 - y1) * offset_scale
    position[0] = float(np.clip(position[0], 0, width - 1))
    position[1] = float(np.clip(position[1], 0, height - 1))
    heading = math.atan2(center[1] - position[1], center[0] - position[0])
    return RobotState(float(position[0]), float(position[1]), heading)


def smooth_point(previous: np.ndarray | None, current: np.ndarray, smoothing: float, max_step: float) -> np.ndarray:
    if previous is None:
        return current.copy()
    smoothing = float(np.clip(smoothing, 0.0, MAX_GUIDANCE_SMOOTHING))
    filtered = smoothing * previous + (1.0 - smoothing) * current
    delta = filtered - previous
    distance = float(np.linalg.norm(delta))
    if max_step > 0.0 and distance > max_step:
        filtered = previous + delta / distance * max_step
    return filtered


def geometric_driving_point(
    center: np.ndarray,
    axes: np.ndarray,
    target: np.ndarray,
    frame_index: int,
    mode: str,
    driving_offset: float,
    sweep_amplitude: float,
    sweep_period: float,
    center_velocity: np.ndarray | None = None,
    lateral_drift_gain: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    target_direction = target - center
    target_distance = float(np.linalg.norm(target_direction))
    rear_direction = (
        REAR_FALLBACK_DIRECTION
        if target_distance < NUMERICAL_EPSILON
        else -target_direction / target_distance
    )
    denominator = math.sqrt(
        (rear_direction[0] / max(1.0, axes[0])) ** 2
        + (rear_direction[1] / max(1.0, axes[1])) ** 2
    )
    edge_distance = 0.0 if denominator < NUMERICAL_EPSILON else 1.0 / denominator
    driving_point = center + rear_direction * (edge_distance + driving_offset)
    lateral_direction = np.array([-rear_direction[1], rear_direction[0]], dtype=float)

    if mode == "sweep":
        phase = 2.0 * math.pi * frame_index / max(1.0, sweep_period)
        driving_point += lateral_direction * sweep_amplitude * math.sin(phase)
    elif mode == "adaptive-sweep" and center_velocity is not None:
        lateral_velocity = float(np.dot(center_velocity, lateral_direction))
        lateral_offset = float(np.clip(lateral_drift_gain * lateral_velocity, -sweep_amplitude, sweep_amplitude))
        driving_point += lateral_direction * lateral_offset

    return driving_point, rear_direction
