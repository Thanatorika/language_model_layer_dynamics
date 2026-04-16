from __future__ import annotations

from collections import defaultdict
from typing import Any

import numpy as np
import torch

from .analysis.dynamics import TrajectoryMetrics, analyze_trajectory
from .analysis.geometry import LayerGeometryResult, fit_layer_pca
from .config import ExperimentConfig
from .data import build_input_samples
from .extraction import extract_hidden_states
from .model import ModelBundle
from .utils import ensure_dir, save_json, set_global_seed
from .visualization import plot_dimensionality_by_layer, plot_pca_scatter, plot_trajectory


def summarize_geometry(results: list[LayerGeometryResult]) -> list[dict[str, Any]]:
    return [
        {
            "layer_name": result.layer_name,
            "n_points": result.n_points,
            "hidden_dim": result.hidden_dim,
            "explained_variance_ratio": result.explained_variance_ratio,
            "intrinsic_dimensionality": result.intrinsic_dimensionality,
            "mean_token_norm": result.mean_token_norm,
            "std_token_norm": result.std_token_norm,
            "projected_points": result.projected_points.tolist(),
        }
        for result in results
    ]


def summarize_trajectory(metrics: TrajectoryMetrics) -> dict[str, float]:
    return {
        "trajectory_length": metrics.trajectory_length,
        "normalized_trajectory_length": metrics.normalized_trajectory_length,
        "curvature": metrics.curvature,
        "normalized_curvature": metrics.normalized_curvature,
        "step_norm_mean": metrics.step_norm_mean,
        "step_norm_std": metrics.step_norm_std,
    }


def aggregate_layer_geometry(
    sample_summaries: list[list[LayerGeometryResult]],
) -> list[dict[str, Any]]:
    if not sample_summaries:
        return []

    layer_count = len(sample_summaries[0])
    aggregated: list[dict[str, Any]] = []
    for layer_index in range(layer_count):
        layer_results = [sample[layer_index] for sample in sample_summaries]
        intrinsic_dims = [result.intrinsic_dimensionality for result in layer_results]
        mean_norms = [result.mean_token_norm for result in layer_results]
        evr1 = [result.explained_variance_ratio[0] for result in layer_results]
        aggregated.append(
            {
                "layer_name": layer_results[0].layer_name,
                "mean_intrinsic_dimensionality": float(np.mean(intrinsic_dims)),
                "std_intrinsic_dimensionality": float(np.std(intrinsic_dims)),
                "mean_token_norm": float(np.mean(mean_norms)),
                "std_token_norm": float(np.std(mean_norms)),
                "mean_explained_variance_ratio_pc1": float(np.mean(evr1)),
                "std_explained_variance_ratio_pc1": float(np.std(evr1)),
            }
        )
    return aggregated


def pooled_layer_geometry(
    hidden_states_per_sample: list[dict[str, torch.Tensor]],
    n_components: int,
) -> list[dict[str, Any]]:
    if not hidden_states_per_sample:
        return []

    layer_names = list(hidden_states_per_sample[0].keys())
    pooled_results: list[dict[str, Any]] = []
    for layer_name in layer_names:
        pooled = torch.cat([sample[layer_name] for sample in hidden_states_per_sample], dim=0)
        geometry = fit_layer_pca(
            layer_name=layer_name,
            hidden_states=pooled,
            n_components=n_components,
        )
        pooled_results.append(
            {
                "layer_name": geometry.layer_name,
                "n_points": geometry.n_points,
                "hidden_dim": geometry.hidden_dim,
                "explained_variance_ratio": geometry.explained_variance_ratio,
                "intrinsic_dimensionality": geometry.intrinsic_dimensionality,
                "mean_token_norm": geometry.mean_token_norm,
                "std_token_norm": geometry.std_token_norm,
            }
        )
    return pooled_results


def run_pipeline(
    *,
    bundle: ModelBundle,
    device: str,
    config: ExperimentConfig,
) -> None:
    set_global_seed(config.seed)
    ensure_dir(config.output_dir)
    ensure_dir(config.figures_dir)
    ensure_dir(config.summaries_dir)

    samples = build_input_samples(
        max_samples_per_category=config.max_samples_per_category,
        random_sequence_length=config.random_sequence_length,
        seed=config.seed,
    )

    category_geometry_for_plot: dict[str, list[LayerGeometryResult]] = {}
    category_geometry_all_samples: dict[str, list[list[LayerGeometryResult]]] = defaultdict(list)
    category_hidden_states_all_samples: dict[str, list[dict[str, torch.Tensor]]] = defaultdict(list)
    category_lengths: dict[str, list[float]] = defaultdict(list)
    category_normalized_lengths: dict[str, list[float]] = defaultdict(list)
    category_curvatures: dict[str, list[float]] = defaultdict(list)
    category_normalized_curvatures: dict[str, list[float]] = defaultdict(list)
    category_step_norm_means: dict[str, list[float]] = defaultdict(list)

    expected_layers = bundle.extraction_spec.expected_num_layers
    print(
        f"Loaded {bundle.model_family} model '{bundle.model_name}' "
        f"with architecture adapter '{bundle.extraction_spec.architecture_name}'."
    )
    print(f"Configured analysis depth: {expected_layers} layers.")

    category_counts: dict[str, int] = defaultdict(int)
    save_json(
        {
            "model_family": bundle.model_family,
            "model_name": bundle.model_name,
            "architecture_name": bundle.extraction_spec.architecture_name,
            "expected_num_layers": expected_layers,
            "device": device,
            "seed": config.seed,
            "max_samples_per_category": config.max_samples_per_category,
            "random_sequence_length": config.random_sequence_length,
            "rnn_cell_type": config.rnn_cell_type,
            "rnn_num_layers": config.rnn_num_layers,
            "rnn_hidden_size": config.rnn_hidden_size,
            "rnn_embedding_dim": config.rnn_embedding_dim,
            "rnn_checkpoint_path": (
                str(config.rnn_checkpoint_path) if config.rnn_checkpoint_path is not None else None
            ),
            "rnn_tokenizer_name_or_path": config.rnn_tokenizer_name_or_path,
        },
        config.summaries_dir / "run_metadata.json",
    )

    for sample in samples:
        sample_index = category_counts[sample.category]
        category_counts[sample.category] += 1

        print("=" * 80)
        print(f"Category: {sample.category} | sample_index: {sample_index}")
        print(f"Text: {sample.text}")

        hidden_states = extract_hidden_states(
            model=bundle.model,
            tokenizer=bundle.tokenizer,
            extraction_spec=bundle.extraction_spec,
            text=sample.text,
            device=device,
        )

        layer_count_without_embedding = len(hidden_states) - 1
        print(f"Captured {len(hidden_states)} hidden state tensors.")
        print(f"Sequential layer outputs captured: {layer_count_without_embedding}")
        if layer_count_without_embedding != expected_layers:
            raise RuntimeError(
                f"Expected {expected_layers} block outputs, got {layer_count_without_embedding}."
            )

        for layer_name, tensor in hidden_states.items():
            print(f"  {layer_name}: shape={tuple(tensor.shape)}")

        geometry_results: list[LayerGeometryResult] = []
        for layer_name, tensor in hidden_states.items():
            geometry = fit_layer_pca(
                layer_name=layer_name,
                hidden_states=tensor,
                n_components=config.pca_components,
            )
            geometry_results.append(geometry)

        print("PCA completed successfully for all captured layers.")

        trajectory_metrics = analyze_trajectory(hidden_states)
        print(
            f"Trajectory length ({sample.category}, sample {sample_index}): "
            f"{trajectory_metrics.trajectory_length:.4f}"
        )
        print(
            f"Trajectory curvature ({sample.category}, sample {sample_index}): "
            f"{trajectory_metrics.curvature:.4f}"
        )
        print(
            f"Normalized trajectory length ({sample.category}, sample {sample_index}): "
            f"{trajectory_metrics.normalized_trajectory_length:.4f}"
        )
        print(
            f"Normalized trajectory curvature ({sample.category}, sample {sample_index}): "
            f"{trajectory_metrics.normalized_curvature:.4f}"
        )

        category_lengths[sample.category].append(trajectory_metrics.trajectory_length)
        category_normalized_lengths[sample.category].append(
            trajectory_metrics.normalized_trajectory_length
        )
        category_curvatures[sample.category].append(trajectory_metrics.curvature)
        category_normalized_curvatures[sample.category].append(
            trajectory_metrics.normalized_curvature
        )
        category_step_norm_means[sample.category].append(trajectory_metrics.step_norm_mean)
        category_geometry_all_samples[sample.category].append(geometry_results)
        category_hidden_states_all_samples[sample.category].append(hidden_states)

        if sample.category not in category_geometry_for_plot:
            category_geometry_for_plot[sample.category] = geometry_results

        sample_figure_dir = config.figures_dir / sample.category
        plot_pca_scatter(geometry_results, sample.category, sample_index, sample_figure_dir)
        plot_trajectory(trajectory_metrics, sample.category, sample_index, sample_figure_dir)

        summary_payload = {
            "category": sample.category,
            "sample_index": sample_index,
            "text": sample.text,
            "geometry": summarize_geometry(geometry_results),
            "trajectory": summarize_trajectory(trajectory_metrics),
        }
        save_json(
            summary_payload,
            config.summaries_dir / f"{sample.category}_sample_{sample_index:02d}.json",
        )

    plot_dimensionality_by_layer(category_geometry_for_plot, config.figures_dir)

    aggregate_summary = {
        category: {
            "mean_trajectory_length": float(np.mean(lengths)),
            "std_trajectory_length": float(np.std(lengths)),
            "mean_normalized_trajectory_length": float(
                np.mean(category_normalized_lengths[category])
            ),
            "std_normalized_trajectory_length": float(
                np.std(category_normalized_lengths[category])
            ),
            "mean_curvature": float(np.mean(category_curvatures[category])),
            "std_curvature": float(np.std(category_curvatures[category])),
            "mean_normalized_curvature": float(
                np.mean(category_normalized_curvatures[category])
            ),
            "std_normalized_curvature": float(
                np.std(category_normalized_curvatures[category])
            ),
            "mean_step_norm": float(np.mean(category_step_norm_means[category])),
            "std_step_norm": float(np.std(category_step_norm_means[category])),
            "layer_geometry_summary": aggregate_layer_geometry(
                category_geometry_all_samples[category]
            ),
            "pooled_layer_geometry": pooled_layer_geometry(
                category_hidden_states_all_samples[category],
                config.pca_components,
            ),
        }
        for category, lengths in category_lengths.items()
    }
    save_json(aggregate_summary, config.summaries_dir / "aggregate_metrics.json")

    print("=" * 80)
    print("Aggregate category-level dynamics summary:")
    for category, payload in aggregate_summary.items():
        print(
            f"  {category}: mean_length={payload['mean_trajectory_length']:.4f}, "
            f"mean_curvature={payload['mean_curvature']:.4f}"
        )
