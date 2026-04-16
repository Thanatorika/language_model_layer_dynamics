from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from .analysis.dynamics import TrajectoryMetrics
from .analysis.geometry import LayerGeometryResult
from .utils import ensure_dir


def plot_pca_scatter(
    geometry_results: list[LayerGeometryResult],
    category: str,
    sample_index: int,
    output_dir: Path,
) -> Path:
    ensure_dir(output_dir)
    fig, axes = plt.subplots(
        nrows=len(geometry_results),
        ncols=1,
        figsize=(7, max(4, 2.75 * len(geometry_results))),
        squeeze=False,
    )

    for axis, result in zip(axes.flat, geometry_results):
        points = result.projected_points
        axis.scatter(points[:, 0], points[:, 1], s=18, alpha=0.8)
        axis.set_title(
            f"{result.layer_name} | EVR={np.round(result.explained_variance_ratio, 3).tolist()}"
        )
        axis.set_xlabel("PC1")
        axis.set_ylabel("PC2")

    fig.suptitle(f"PCA scatter by layer | category={category} | sample={sample_index}")
    fig.tight_layout()
    path = output_dir / f"{category}_sample_{sample_index:02d}_pca_scatter.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_trajectory(
    metrics: TrajectoryMetrics,
    category: str,
    sample_index: int,
    output_dir: Path,
) -> Path:
    ensure_dir(output_dir)
    trajectory = metrics.trajectory

    if trajectory.shape[1] >= 2:
        x_values = trajectory[:, 0]
        y_values = trajectory[:, 1]
    else:
        x_values = np.arange(trajectory.shape[0])
        y_values = trajectory[:, 0]

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(x_values, y_values, marker="o")
    for idx, (x_value, y_value) in enumerate(zip(x_values, y_values)):
        ax.annotate(str(idx), (x_value, y_value))
    ax.set_title(
        f"Final-token trajectory | len={metrics.trajectory_length:.3f} | curv={metrics.curvature:.3f}"
    )
    ax.set_xlabel("Axis 1")
    ax.set_ylabel("Axis 2")

    path = output_dir / f"{category}_sample_{sample_index:02d}_trajectory.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_dimensionality_by_layer(
    category_to_geometry: dict[str, list[LayerGeometryResult]],
    output_dir: Path,
) -> Path:
    ensure_dir(output_dir)
    fig, ax = plt.subplots(figsize=(8, 5))

    for category, results in category_to_geometry.items():
        layer_indices = list(range(len(results)))
        intrinsic_dims = [result.intrinsic_dimensionality for result in results]
        ax.plot(layer_indices, intrinsic_dims, marker="o", label=category)

    ax.set_title("Intrinsic dimensionality across layers")
    ax.set_xlabel("Layer index")
    ax.set_ylabel("Participation-ratio dimensionality")
    ax.legend()

    path = output_dir / "intrinsic_dimensionality_by_layer.png"
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return path
