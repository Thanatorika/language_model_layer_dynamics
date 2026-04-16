from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

LOCAL_CACHE_DIR = ROOT / ".cache"
MPL_CACHE_DIR = LOCAL_CACHE_DIR / "matplotlib"
MPL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CACHE_DIR))

import matplotlib.pyplot as plt
import numpy as np

from rep_dynamics.analysis.similarity import align_token_matrices, linear_cka


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_run(run_dir: Path) -> dict:
    summaries_dir = run_dir / "summaries"
    aggregate = load_json(summaries_dir / "aggregate_metrics.json")
    metadata_path = summaries_dir / "run_metadata.json"
    metadata = (
        load_json(metadata_path)
        if metadata_path.exists()
        else {
            "model_family": "unknown",
            "model_name": run_dir.name,
            "expected_num_layers": None,
        }
    )
    sample_files = sorted(summaries_dir.glob("*_sample_*.json"))
    samples = [load_json(path) for path in sample_files]
    return {
        "run_dir": run_dir,
        "aggregate": aggregate,
        "metadata": metadata,
        "samples": samples,
    }


def sample_lookup_by_category(run: dict) -> dict[str, list[dict]]:
    grouped: dict[str, list[dict]] = {}
    for sample in run["samples"]:
        grouped.setdefault(sample["category"], []).append(sample)
    grouped = {key: sorted(value, key=lambda item: item["sample_index"]) for key, value in grouped.items()}
    return grouped


def expected_layers(run: dict) -> int | None:
    value = run["metadata"].get("expected_num_layers")
    return int(value) if value is not None else None


def build_table_rows(left: dict, right: dict) -> list[tuple[str, list[str]]]:
    categories = sorted(set(left["aggregate"]) | set(right["aggregate"]))
    rows: list[tuple[str, list[str]]] = []
    left_layers = expected_layers(left)
    right_layers = expected_layers(right)
    metrics = [
        ("mean_trajectory_length", "Total trajectory length"),
        ("mean_step_norm", "Trajectory length per layer step"),
        ("mean_normalized_trajectory_length", "Total normalized trajectory length"),
        ("mean_curvature", "Curvature"),
        ("mean_normalized_curvature", "Normalized curvature"),
    ]
    for category in categories:
        left_metrics = left["aggregate"][category]
        right_metrics = right["aggregate"][category]
        for key, label in metrics:
            if key not in left_metrics or key not in right_metrics:
                continue
            rows.append(
                (
                    f"{category} | {label}",
                    [
                        f"{left_metrics[key]:.4f}",
                        f"{right_metrics[key]:.4f}",
                        f"{(left_metrics[key] - right_metrics[key]):.4f}",
                    ],
                )
            )
        if left_layers and right_layers:
            left_value = left_metrics["mean_normalized_trajectory_length"] / left_layers
            right_value = right_metrics["mean_normalized_trajectory_length"] / right_layers
            rows.append(
                (
                    f"{category} | Normalized trajectory length per layer step",
                    [
                        f"{left_value:.4f}",
                        f"{right_value:.4f}",
                        f"{(left_value - right_value):.4f}",
                    ],
                )
            )
    return rows


def layer_series(run: dict, category: str, field: str) -> tuple[list[str], list[float]]:
    summary = run["aggregate"][category].get("layer_geometry_summary", [])
    return [item["layer_name"] for item in summary], [float(item[field]) for item in summary]


def pooled_layer_series(run: dict, category: str, field: str) -> tuple[list[str], list[float]]:
    summary = run["aggregate"][category].get("pooled_layer_geometry", [])
    return [item["layer_name"] for item in summary], [item[field] for item in summary]


def plot_layerwise_comparison(left: dict, right: dict, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    categories = sorted(set(left["aggregate"]) & set(right["aggregate"]))
    fields = [
        ("mean_intrinsic_dimensionality", "Intrinsic dimensionality"),
        ("mean_explained_variance_ratio_pc1", "PC1 explained variance"),
        ("mean_token_norm", "Mean token norm"),
    ]

    for category in categories:
        fig, axes = plt.subplots(nrows=len(fields), ncols=1, figsize=(8, 10), squeeze=False)
        for axis, (field, title) in zip(axes.flat, fields):
            left_layers, left_values = layer_series(left, category, field)
            right_layers, right_values = layer_series(right, category, field)
            if not left_layers or not right_layers:
                axis.set_visible(False)
                continue
            left_x = np.arange(len(left_layers))
            right_x = np.arange(len(right_layers))
            axis.plot(left_x, left_values, marker="o", label=left["metadata"]["model_name"])
            axis.plot(right_x, right_values, marker="o", label=right["metadata"]["model_name"])
            axis.set_title(f"{category} | {title}")
            axis.set_xlabel("Layer index")
            axis.set_ylabel(title)
            axis.legend()
        fig.tight_layout()
        fig.savefig(output_dir / f"{category}_layerwise_comparison.png", dpi=200, bbox_inches="tight")
        plt.close(fig)

        pooled_fields = [
            ("intrinsic_dimensionality", "Pooled intrinsic dimensionality"),
            ("explained_variance_ratio", "Pooled PC1 explained variance"),
        ]
        fig, axes = plt.subplots(nrows=len(pooled_fields), ncols=1, figsize=(8, 7), squeeze=False)
        for axis, (field, title) in zip(axes.flat, pooled_fields):
            left_layers, left_values = pooled_layer_series(left, category, field)
            right_layers, right_values = pooled_layer_series(right, category, field)
            if field == "explained_variance_ratio":
                left_values = [value[0] if isinstance(value, list) else value for value in left_values]
                right_values = [value[0] if isinstance(value, list) else value for value in right_values]
            if not left_layers or not right_layers:
                axis.set_visible(False)
                continue
            axis.plot(np.arange(len(left_layers)), left_values, marker="o", label=left["metadata"]["model_name"])
            axis.plot(
                np.arange(len(right_layers)),
                right_values,
                marker="o",
                label=right["metadata"]["model_name"],
            )
            axis.set_title(f"{category} | {title}")
            axis.set_xlabel("Layer index")
            axis.set_ylabel(title)
            axis.legend()
        fig.tight_layout()
        fig.savefig(
            output_dir / f"{category}_pooled_geometry_comparison.png",
            dpi=200,
            bbox_inches="tight",
        )
        plt.close(fig)


def cka_matrix_for_category(left: dict, right: dict, category: str) -> tuple[list[str], list[str], np.ndarray]:
    left_samples = sample_lookup_by_category(left).get(category, [])
    right_samples = sample_lookup_by_category(right).get(category, [])
    pair_count = min(len(left_samples), len(right_samples))
    if pair_count == 0:
        return [], [], np.zeros((0, 0))

    left_layers = [item["layer_name"] for item in left_samples[0]["geometry"]]
    right_layers = [item["layer_name"] for item in right_samples[0]["geometry"]]
    cka_scores = np.zeros((len(left_layers), len(right_layers)), dtype=float)

    for i, left_layer in enumerate(left_layers):
        for j, right_layer in enumerate(right_layers):
            pair_scores: list[float] = []
            for sample_index in range(pair_count):
                left_points = np.asarray(left_samples[sample_index]["geometry"][i]["projected_points"])
                right_points = np.asarray(right_samples[sample_index]["geometry"][j]["projected_points"])
                left_aligned, right_aligned = align_token_matrices(left_points, right_points)
                if left_aligned.shape[0] < 2:
                    continue
                pair_scores.append(linear_cka(left_aligned, right_aligned))
            cka_scores[i, j] = float(np.mean(pair_scores)) if pair_scores else 0.0
    return left_layers, right_layers, cka_scores


def plot_cka_heatmaps(left: dict, right: dict, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    categories = sorted(set(left["aggregate"]) & set(right["aggregate"]))
    for category in categories:
        left_layers, right_layers, matrix = cka_matrix_for_category(left, right, category)
        if matrix.size == 0:
            continue
        fig, ax = plt.subplots(figsize=(7, 6))
        image = ax.imshow(matrix, aspect="auto", origin="lower", vmin=0.0, vmax=1.0, cmap="viridis")
        ax.set_title(f"{category} | Layer-wise CKA")
        ax.set_xlabel(right["metadata"]["model_name"])
        ax.set_ylabel(left["metadata"]["model_name"])
        ax.set_xticks(np.arange(len(right_layers)))
        ax.set_yticks(np.arange(len(left_layers)))
        ax.set_xticklabels(right_layers, rotation=90, fontsize=7)
        ax.set_yticklabels(left_layers, fontsize=7)
        fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
        fig.tight_layout()
        fig.savefig(output_dir / f"{category}_cka_heatmap.png", dpi=200, bbox_inches="tight")
        plt.close(fig)


def write_report(left: dict, right: dict, output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    report_path = output_dir / "comparison_report.md"
    rows = build_table_rows(left, right)

    lines: list[str] = []
    lines.append("# Representation Comparison Report")
    lines.append("")
    lines.append("## What This Project Measures")
    lines.append("")
    lines.append(
        "This project treats each layer of a language model as a step in a dynamical system. "
        "For a given input sequence, every layer produces a hidden-state cloud over tokens. "
        "We then ask two related questions: how the token cloud is shaped within a layer, "
        "and how the representation of a token moves from layer to layer."
    )
    lines.append("")
    lines.append(
        "For researchers with an LLM background, the geometry side is about anisotropy, compression, "
        "and whether token representations collapse onto a few dominant directions. The dynamics side "
        "is about whether later layers keep moving in a mostly straight direction, or keep turning as "
        "they integrate context."
    )
    lines.append("")
    lines.append(
        "For researchers with a computational neuroscience background, the project is analogous to "
        "tracking population activity manifolds across processing stages. PCA and participation-ratio "
        "dimensionality summarize the shape of the activity manifold, while trajectory length and "
        "curvature summarize how a neural state evolves across successive transformations."
    )
    lines.append("")
    lines.append("## Reliability Improvements In This Version")
    lines.append("")
    lines.append(
        "- Both runs can now be compared with matched depth, and the pipeline records run metadata."
    )
    lines.append(
        "- Trajectories are reported both in raw hidden-state scale and after per-layer vector normalization."
    )
    lines.append(
        "- Category summaries now include layer-wise averages of intrinsic dimensionality, PC1 variance, and token norms across samples."
    )
    lines.append(
        "- Runs also store pooled token geometry across prompts, which is often more informative than single-sequence PCA."
    )
    lines.append(
        "- The comparison tool now also computes layer-wise CKA heatmaps, which measure representational similarity across models."
    )
    lines.append(
        "- The RNN loader can optionally load a checkpoint, making it possible to compare against a trained recurrent language model instead of only a random baseline."
    )
    lines.append("")
    lines.append("## Run Metadata")
    lines.append("")
    lines.append(
        f"- Run A: `{left['metadata']['model_family']}` / `{left['metadata']['model_name']}` "
        f"with `{left['metadata']['expected_num_layers']}` layers"
    )
    lines.append(
        f"- Run B: `{right['metadata']['model_family']}` / `{right['metadata']['model_name']}` "
        f"with `{right['metadata']['expected_num_layers']}` layers"
    )
    lines.append("")
    lines.append("## Aggregate Comparison")
    lines.append("")
    lines.append("| Metric | Run A | Run B | A - B |")
    lines.append("|---|---:|---:|---:|")
    for label, values in rows:
        lines.append(f"| {label} | {values[0]} | {values[1]} | {values[2]} |")
    lines.append("")
    lines.append("## Interpretation Guide")
    lines.append("")
    lines.append(
        "- High total trajectory length mixes geometry with representation scale and model depth, so it is useful but not fully architecture-invariant."
    )
    lines.append(
        "- When the two runs have different numbers of layers, compare `Trajectory length per layer step` and `Normalized trajectory length per layer step` more than total path length."
    )
    lines.append(
        "- High normalized trajectory length per layer step means the representation changes direction substantially even after removing norm differences and depth effects."
    )
    lines.append(
        "- High curvature means successive layer updates keep turning rather than following one stable direction. Curvature is already averaged over local turns, so it is less sensitive to total depth than total path length."
    )
    lines.append(
        "- High PC1 variance and low intrinsic dimensionality indicate anisotropic or compressed representations."
    )
    lines.append("")
    lines.append("## Cautions")
    lines.append("")
    lines.append(
        "- A pretrained transformer versus an untrained RNN is not a pure architecture comparison; training and tokenization both matter."
    )
    lines.append(
        "- Sequence tokenization still differs across models unless both use the same tokenizer family."
    )
    lines.append(
        "- The current PCA is within-sequence over tokens. For stronger geometric claims, also analyze pooled token sets across prompts."
    )
    lines.append(
        "- The current CKA uses 2D PCA projections saved in sample summaries. If you want a stronger similarity analysis, store full hidden states or higher-dimensional projections for comparison."
    )
    lines.append("")
    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare two saved representation-analysis runs.")
    parser.add_argument("--run-a", type=str, required=True)
    parser.add_argument("--run-b", type=str, required=True)
    parser.add_argument("--output-dir", type=str, default="outputs/comparisons/latest")
    return parser.parse_args()


def resolve_run_dir(path_str: str) -> Path:
    path = Path(path_str)
    if path.is_absolute():
        return path
    if path.parts and path.parts[0] == "outputs":
        return ROOT / path
    return ROOT / "outputs" / path


def main() -> None:
    args = parse_args()
    run_a = load_run(resolve_run_dir(args.run_a))
    run_b = load_run(resolve_run_dir(args.run_b))
    output_dir = resolve_run_dir(args.output_dir)
    plot_layerwise_comparison(run_a, run_b, output_dir)
    plot_cka_heatmaps(run_a, run_b, output_dir)
    report_path = write_report(run_a, run_b, output_dir)
    print(f"Wrote comparison report to: {report_path}")


if __name__ == "__main__":
    main()
