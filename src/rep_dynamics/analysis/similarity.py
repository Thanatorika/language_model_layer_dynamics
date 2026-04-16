from __future__ import annotations

import numpy as np


def center_gram(matrix: np.ndarray) -> np.ndarray:
    n = matrix.shape[0]
    identity = np.eye(n)
    ones = np.ones((n, n)) / n
    h = identity - ones
    return h @ matrix @ h


def linear_hsic(x: np.ndarray, y: np.ndarray) -> float:
    k = center_gram(x @ x.T)
    l = center_gram(y @ y.T)
    return float(np.sum(k * l))


def linear_cka(x: np.ndarray, y: np.ndarray, eps: float = 1e-12) -> float:
    hsic_xy = linear_hsic(x, y)
    hsic_xx = linear_hsic(x, x)
    hsic_yy = linear_hsic(y, y)
    denom = np.sqrt(max(hsic_xx, eps) * max(hsic_yy, eps))
    return float(hsic_xy / denom)


def align_token_matrices(x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    n = min(x.shape[0], y.shape[0])
    return x[:n], y[:n]
