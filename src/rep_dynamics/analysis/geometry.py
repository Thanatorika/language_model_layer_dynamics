from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from sklearn.decomposition import PCA


@dataclass
class LayerGeometryResult:
    layer_name: str
    n_points: int
    hidden_dim: int
    explained_variance_ratio: list[float]
    intrinsic_dimensionality: float
    mean_token_norm: float
    std_token_norm: float
    projected_points: np.ndarray


def participation_ratio_dimensionality(array: np.ndarray) -> float:
    centered = array - array.mean(axis=0, keepdims=True)
    if centered.shape[0] < 2:
        return 1.0

    covariance = np.cov(centered, rowvar=False)
    eigenvalues = np.linalg.eigvalsh(covariance)
    eigenvalues = np.clip(eigenvalues, a_min=0.0, a_max=None)
    total = float(np.sum(eigenvalues))
    squared_total = float(np.sum(eigenvalues**2))

    if total == 0.0 or squared_total == 0.0:
        return 1.0
    return (total**2) / squared_total


def fit_layer_pca(
    layer_name: str,
    hidden_states: torch.Tensor,
    n_components: int = 2,
) -> LayerGeometryResult:
    # Upcast fp16 hidden states before PCA and norm computations to avoid overflow.
    array = hidden_states.to(torch.float32).numpy()
    n_points, hidden_dim = array.shape
    safe_components = max(1, min(n_components, n_points, hidden_dim))

    pca = PCA(n_components=safe_components)
    projected = pca.fit_transform(array)

    explained_variance = pca.explained_variance_ratio_.tolist()
    intrinsic_dim = participation_ratio_dimensionality(array)
    norms = np.linalg.norm(array, axis=1)

    if projected.shape[1] == 1:
        projected = np.concatenate([projected, np.zeros((projected.shape[0], 1))], axis=1)

    return LayerGeometryResult(
        layer_name=layer_name,
        n_points=n_points,
        hidden_dim=hidden_dim,
        explained_variance_ratio=explained_variance,
        intrinsic_dimensionality=float(intrinsic_dim),
        mean_token_norm=float(np.mean(norms)),
        std_token_norm=float(np.std(norms)),
        projected_points=projected[:, :2],
    )
