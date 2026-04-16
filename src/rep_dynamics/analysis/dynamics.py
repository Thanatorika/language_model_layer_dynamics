from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class TrajectoryMetrics:
    trajectory: np.ndarray
    trajectory_length: float
    normalized_trajectory_length: float
    curvature: float
    normalized_curvature: float
    step_norm_mean: float
    step_norm_std: float


def build_final_token_trajectory(hidden_states_by_layer: dict[str, torch.Tensor]) -> np.ndarray:
    named_vectors = [
        (layer_name, hidden[-1].to(torch.float32).numpy())
        for layer_name, hidden in hidden_states_by_layer.items()
    ]
    if not named_vectors:
        raise ValueError("No hidden states were provided for trajectory construction.")

    target_dim = named_vectors[-1][1].shape[0]
    filtered_vectors = [vector for _name, vector in named_vectors if vector.shape[0] == target_dim]

    if len(filtered_vectors) < 2:
        min_dim = min(vector.shape[0] for _name, vector in named_vectors)
        filtered_vectors = [vector[:min_dim] for _name, vector in named_vectors]

    return np.stack(filtered_vectors, axis=0)


def compute_trajectory_length(trajectory: np.ndarray) -> float:
    trajectory = np.asarray(trajectory, dtype=np.float64)
    if trajectory.shape[0] < 2:
        return 0.0
    steps = trajectory[1:] - trajectory[:-1]
    return float(np.linalg.norm(steps, axis=1).sum())


def normalize_trajectory(trajectory: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    trajectory = np.asarray(trajectory, dtype=np.float64)
    norms = np.linalg.norm(trajectory, axis=1, keepdims=True)
    return trajectory / np.clip(norms, a_min=eps, a_max=None)


def compute_step_statistics(trajectory: np.ndarray) -> tuple[float, float]:
    trajectory = np.asarray(trajectory, dtype=np.float64)
    if trajectory.shape[0] < 2:
        return 0.0, 0.0
    step_norms = np.linalg.norm(trajectory[1:] - trajectory[:-1], axis=1)
    return float(np.mean(step_norms)), float(np.std(step_norms))


def compute_average_curvature(trajectory: np.ndarray) -> float:
    trajectory = np.asarray(trajectory, dtype=np.float64)
    if trajectory.shape[0] < 3:
        return 0.0

    steps = trajectory[1:] - trajectory[:-1]
    norms = np.linalg.norm(steps, axis=1)
    angles: list[float] = []

    for idx in range(len(steps) - 1):
        if norms[idx] == 0.0 or norms[idx + 1] == 0.0:
            continue
        cosine = np.dot(steps[idx], steps[idx + 1]) / (norms[idx] * norms[idx + 1])
        cosine = float(np.clip(cosine, -1.0, 1.0))
        angles.append(float(np.arccos(cosine)))

    if not angles:
        return 0.0
    return float(np.mean(angles))


def analyze_trajectory(hidden_states_by_layer: dict[str, torch.Tensor]) -> TrajectoryMetrics:
    trajectory = build_final_token_trajectory(hidden_states_by_layer)
    normalized_trajectory = normalize_trajectory(trajectory)
    step_norm_mean, step_norm_std = compute_step_statistics(trajectory)
    return TrajectoryMetrics(
        trajectory=trajectory,
        trajectory_length=compute_trajectory_length(trajectory),
        normalized_trajectory_length=compute_trajectory_length(normalized_trajectory),
        curvature=compute_average_curvature(trajectory),
        normalized_curvature=compute_average_curvature(normalized_trajectory),
        step_norm_mean=step_norm_mean,
        step_norm_std=step_norm_std,
    )
