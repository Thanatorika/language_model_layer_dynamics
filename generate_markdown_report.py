from __future__ import annotations

import argparse
import json
import os
import sys
import textwrap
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


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def resolve_output_dir(path_str: str) -> Path:
    path = Path(path_str)
    if path.is_absolute():
        return path
    if path.parts and path.parts[0] == "outputs":
        return ROOT / path
    return ROOT / "outputs" / path


def relpath(from_file: Path, to_path: Path) -> str:
    return os.path.relpath(to_path, start=from_file.parent)


def best_metric(history: list[dict], key: str) -> float | None:
    values = [row[key] for row in history if key in row]
    return float(min(values)) if values else None


def training_curve_image(
    *,
    output_path: Path,
    rnn_training: dict,
    gpt2_training: dict,
) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 1, figsize=(10, 9))
    fig.suptitle("Training Curves", fontsize=18, fontweight="bold")

    for axis, training, title in [
        (axes[0], gpt2_training, "GPT-2 Fine-tuning"),
        (axes[1], rnn_training, "12-layer GRU Training"),
    ]:
        history = training["history"]
        train_steps = [row["step"] for row in history]
        train_losses = [row["train_loss"] for row in history]
        val_steps = [row["step"] for row in history if "val_loss" in row]
        val_losses = [row["val_loss"] for row in history if "val_loss" in row]
        axis.plot(train_steps, train_losses, label="train_loss", linewidth=2)
        if val_steps:
            axis.plot(val_steps, val_losses, label="val_loss", linewidth=2, marker="o")
        axis.set_title(title)
        axis.set_xlabel("Step")
        axis.set_ylabel("Loss")
        axis.legend()
        best_val = best_metric(history, "val_loss")
        if best_val is not None:
            axis.text(
                0.02,
                0.95,
                f"best_val={best_val:.3f}",
                transform=axis.transAxes,
                va="top",
                fontsize=10,
            )
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(output_path, dpi=180, bbox_inches="tight")
    plt.close(fig)


def metric_table(gpt2_metrics: dict, rnn_metrics: dict) -> str:
    lines = [
        "| Category | Metric | GPT-2 | 12-layer GRU |",
        "|---|---|---:|---:|",
    ]
    for category in ["normal_text", "reasoning", "random_words"]:
        lines.extend(
            [
                f"| {category} | raw trajectory length | {gpt2_metrics[category]['mean_trajectory_length']:.4f} | {rnn_metrics[category]['mean_trajectory_length']:.4f} |",
                f"| {category} | normalized trajectory length | {gpt2_metrics[category]['mean_normalized_trajectory_length']:.4f} | {rnn_metrics[category]['mean_normalized_trajectory_length']:.4f} |",
                f"| {category} | curvature | {gpt2_metrics[category]['mean_curvature']:.4f} | {rnn_metrics[category]['mean_curvature']:.4f} |",
                f"| {category} | normalized curvature | {gpt2_metrics[category]['mean_normalized_curvature']:.4f} | {rnn_metrics[category]['mean_normalized_curvature']:.4f} |",
                f"| {category} | mean step norm | {gpt2_metrics[category]['mean_step_norm']:.4f} | {rnn_metrics[category]['mean_step_norm']:.4f} |",
            ]
        )
    return "\n".join(lines)


def training_summary_table(rnn_training: dict, gpt2_training: dict) -> str:
    rnn_history = rnn_training["history"]
    gpt2_history = gpt2_training["history"]
    rnn_best_val = best_metric(rnn_history, "val_loss")
    gpt2_best_val = best_metric(gpt2_history, "val_loss")
    return "\n".join(
        [
            "| Model | Final train loss | Best val loss | Train chunks | Val chunks |",
            "|---|---:|---:|---:|---:|",
            f"| GPT-2 | {gpt2_history[-1]['train_loss']:.4f} | {gpt2_best_val:.4f} | {gpt2_training.get('train_chunks', 'n/a')} | {gpt2_training.get('val_chunks', 'n/a')} |",
            f"| 12-layer GRU | {rnn_history[-1]['train_loss']:.4f} | {rnn_best_val:.4f} | {rnn_training.get('train_chunks', 'n/a')} | {rnn_training.get('val_chunks', 'n/a')} |",
        ]
    )


def pooled_observation_lines(gpt2_metrics: dict, rnn_metrics: dict) -> list[str]:
    lines: list[str] = []
    for category in ["normal_text", "reasoning", "random_words"]:
        g_last = gpt2_metrics[category]["pooled_layer_geometry"][-1]
        r_last = rnn_metrics[category]["pooled_layer_geometry"][-1]
        lines.append(
            f"- `{category}` last-layer pooled PC1 explained variance: GPT-2 `{g_last['explained_variance_ratio'][0]:.4f}` vs GRU `{r_last['explained_variance_ratio'][0]:.4f}`."
        )
    return lines


def build_report(
    *,
    output_md: Path,
    training_curve_path: Path,
    comparison_dir: Path,
    gpt2_meta: dict,
    rnn_meta: dict,
    gpt2_metrics: dict,
    rnn_metrics: dict,
    gpt2_training: dict,
    rnn_training: dict,
) -> str:
    lines: list[str] = []
    lines.append("# Transformer vs RNN Representation Report")
    lines.append("")
    lines.append("## Executive Summary")
    lines.append("")
    bullets = [
        "This report summarizes the latest full CUDA experiment comparing a fine-tuned GPT-2 with a trained 12-layer GRU language model.",
        "Both models were compared at matched depth, and the GRU used the GPT-2 tokenizer so that tokenization differences were reduced as much as possible.",
        "Across all three input categories, GPT-2 shows much larger raw trajectory length, while the GRU shows much larger normalized trajectory length and curvature.",
        "The pooled geometry results indicate that the GRU remains more strongly compressed onto a dominant axis in late layers, whereas GPT-2 preserves more category-dependent structure.",
        "The figures embedded below are ready to reuse in slides, docs, or further editing workflows.",
    ]
    for bullet in bullets:
        lines.append(f"- {bullet}")
    lines.append("")

    lines.append("## Experiment Setup")
    lines.append("")
    setup_lines = [
        f"- Device: `{gpt2_meta['device']}`",
        f"- Transformer run: `{gpt2_meta['model_name']}` with `{gpt2_meta['expected_num_layers']}` layers",
        f"- RNN run: `{rnn_meta['model_name']}` with `{rnn_meta['rnn_num_layers']}` layers, `{rnn_meta['rnn_cell_type']}` cell, hidden size `{rnn_meta['rnn_hidden_size']}`",
        f"- Shared tokenizer for the RNN: `{rnn_meta['rnn_tokenizer_name_or_path']}`",
        f"- Analysis samples per category: `{gpt2_meta['max_samples_per_category']}`",
        "- Categories: `normal_text`, `reasoning`, `random_words`",
        "- Geometry metrics: PCA explained variance, participation-ratio intrinsic dimensionality, token norm statistics",
        "- Dynamics metrics: raw trajectory length, normalized trajectory length, curvature, normalized curvature, step norm",
        "- Post-hoc similarity: pooled token geometry and layer-wise CKA heatmaps",
    ]
    lines.extend(setup_lines)
    lines.append("")

    lines.append("## Training Results")
    lines.append("")
    lines.append(training_summary_table(rnn_training, gpt2_training))
    lines.append("")
    lines.append(f"![Training curves]({relpath(output_md, training_curve_path)})")
    lines.append("")

    lines.append("## Aggregate Comparison")
    lines.append("")
    lines.append(metric_table(gpt2_metrics, rnn_metrics))
    lines.append("")
    lines.append(
        "Interpretation: raw trajectory length still mixes geometry with hidden-state scale, while normalized trajectory length and normalized curvature are more useful for comparing how much the representation changes direction across layers."
    )
    lines.append("")

    lines.append("## Main Findings")
    lines.append("")
    findings = [
        (
            f"GPT-2 raw trajectory length is highest on `random_words` "
            f"({gpt2_metrics['random_words']['mean_trajectory_length']:.1f}) and lower on `normal_text` "
            f"({gpt2_metrics['normal_text']['mean_trajectory_length']:.1f}), which suggests stronger category dependence."
        ),
        (
            f"The GRU has consistently much higher normalized trajectory length "
            f"({rnn_metrics['normal_text']['mean_normalized_trajectory_length']:.1f} to "
            f"{rnn_metrics['random_words']['mean_normalized_trajectory_length']:.1f}) than GPT-2 "
            f"({gpt2_metrics['normal_text']['mean_normalized_trajectory_length']:.1f} to "
            f"{gpt2_metrics['reasoning']['mean_normalized_trajectory_length']:.1f})."
        ),
        (
            f"The GRU also has higher curvature across all categories "
            f"({rnn_metrics['normal_text']['mean_curvature']:.2f} to {rnn_metrics['reasoning']['mean_curvature']:.2f}) "
            f"than GPT-2 ({gpt2_metrics['normal_text']['mean_curvature']:.2f} to {gpt2_metrics['random_words']['mean_curvature']:.2f})."
        ),
        "This combination is consistent with an attractor-like recurrent dynamics picture for the GRU and a more category-sensitive geometric reparameterization picture for GPT-2.",
    ]
    for finding in findings:
        lines.append(f"- {finding}")
    lines.append("")

    lines.append("## Metric Notes")
    lines.append("")
    lines.append(
        "`mean token norm` is the average L2 norm of the token vectors inside one layer. "
        "For a hidden-state matrix with shape `[seq_len, hidden_dim]`, the pipeline computes the Euclidean norm of each token vector and then averages across tokens. "
        "This metric is a measure of representation magnitude or hidden-state energy, not a direct measure of token similarity."
    )
    lines.append("")
    lines.append(
        "This matters because raw trajectory length depends both on direction changes and on the overall scale of the hidden states. "
        "A model can have a long raw trajectory partly because its vectors have large norm. "
        "That is why the report also includes normalized trajectory length and normalized curvature, which remove part of the magnitude effect and focus more on directional changes."
    )
    lines.append("")

    lines.append("## Why The Last GPT-2 Layer Looks Different")
    lines.append("")
    lines.append(
        "In this run, GPT-2 shows a strong pattern in which middle and late layers become highly compressed, but the last block partially re-expands the representation. "
        "For example, in `normal_text`, the penultimate layer has very high PC1 explained variance and intrinsic dimensionality near 1, while the final captured layer shows lower PC1 dominance and higher intrinsic dimensionality. "
        "That pattern is much weaker or absent in the GRU."
    )
    lines.append("")
    lines.append(
        "A useful interpretation is that GPT-2 uses its middle layers to align and compress the token cloud into a small active subspace, then uses the final block to reshape the representation into a form that is more useful for next-token prediction. "
        "In contrast, the recurrent model behaves more like a stable attractor-style compressor: once the state becomes low-dimensional, it stays low-dimensional through the final layer instead of reopening new directions."
    )
    lines.append("")
    lines.append(
        "One technical caveat is important here: the current GPT-2 extractor captures the embedding layer and each transformer block output, but it does not separately capture the final `ln_f` readout normalization. "
        "So the report currently shows the special behavior of the last transformer block, not yet the fully normalized readout state used directly before the output head."
    )
    lines.append("")

    lines.append("## Pooled Geometry Highlights")
    lines.append("")
    lines.extend(pooled_observation_lines(gpt2_metrics, rnn_metrics))
    lines.append("")

    for category in ["normal_text", "reasoning", "random_words"]:
        lines.append(f"## {category}")
        lines.append("")
        lines.append(
            f"![{category} layerwise comparison]({relpath(output_md, comparison_dir / f'{category}_layerwise_comparison.png')})"
        )
        lines.append("")
        lines.append(
            f"![{category} pooled geometry comparison]({relpath(output_md, comparison_dir / f'{category}_pooled_geometry_comparison.png')})"
        )
        lines.append("")
        lines.append(
            f"![{category} CKA heatmap]({relpath(output_md, comparison_dir / f'{category}_cka_heatmap.png')})"
        )
        lines.append("")

    lines.append("## Caveats")
    lines.append("")
    caveats = [
        "This is a trained transformer versus a trained recurrent model, but they are still not matched in parameter count or architecture family.",
        "The current CKA is computed on the 2D PCA projections saved in the sample summaries rather than the full hidden-state matrices, so it is useful for presentation but not yet the strongest possible representation-similarity analysis.",
        "The training corpus is still synthetic and relatively small, so the results are best interpreted as controlled research probes rather than final claims about large-scale pretrained systems.",
    ]
    for caveat in caveats:
        lines.append(f"- {caveat}")
    lines.append("")

    lines.append("## Reuse Notes")
    lines.append("")
    reuse = [
        "This Markdown file is generated automatically and can be edited directly.",
        "All figure references are relative links, so the report stays portable inside the repository.",
        "You can regenerate the report with `python generate_markdown_report.py` after running a new experiment.",
    ]
    for item in reuse:
        lines.append(f"- {item}")
    lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate a reusable Markdown report for the latest CUDA run.")
    parser.add_argument("--gpt2-analysis-dir", type=str, default="outputs/analyses/gpt2_12l_cuda_full")
    parser.add_argument("--rnn-analysis-dir", type=str, default="outputs/analyses/rnn_12l_cuda_full")
    parser.add_argument("--gpt2-training-dir", type=str, default="outputs/training/gpt2_12l_cuda_full")
    parser.add_argument("--rnn-training-dir", type=str, default="outputs/training/rnn_12l_cuda_full")
    parser.add_argument(
        "--comparison-dir",
        type=str,
        default="outputs/comparisons/gpt2_12l_cuda_full_vs_rnn_12l_cuda_full",
    )
    parser.add_argument(
        "--output-md",
        type=str,
        default="outputs/reports/gpt2_vs_rnn_cuda_full_report.md",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    gpt2_analysis = resolve_output_dir(args.gpt2_analysis_dir)
    rnn_analysis = resolve_output_dir(args.rnn_analysis_dir)
    gpt2_training_dir = resolve_output_dir(args.gpt2_training_dir)
    rnn_training_dir = resolve_output_dir(args.rnn_training_dir)
    comparison_dir = resolve_output_dir(args.comparison_dir)
    output_md = resolve_output_dir(args.output_md)
    output_md.parent.mkdir(parents=True, exist_ok=True)

    gpt2_metrics = load_json(gpt2_analysis / "summaries" / "aggregate_metrics.json")
    rnn_metrics = load_json(rnn_analysis / "summaries" / "aggregate_metrics.json")
    gpt2_meta = load_json(gpt2_analysis / "summaries" / "run_metadata.json")
    rnn_meta = load_json(rnn_analysis / "summaries" / "run_metadata.json")
    gpt2_training = load_json(gpt2_training_dir / "training_summary.json")
    rnn_training = load_json(rnn_training_dir / "training_summary.json")

    assets_dir = output_md.parent / "gpt2_vs_rnn_cuda_full_assets"
    assets_dir.mkdir(parents=True, exist_ok=True)
    training_curve_path = assets_dir / "training_curves.png"
    training_curve_image(
        output_path=training_curve_path,
        rnn_training=rnn_training,
        gpt2_training=gpt2_training,
    )

    report = build_report(
        output_md=output_md,
        training_curve_path=training_curve_path,
        comparison_dir=comparison_dir,
        gpt2_meta=gpt2_meta,
        rnn_meta=rnn_meta,
        gpt2_metrics=gpt2_metrics,
        rnn_metrics=rnn_metrics,
        gpt2_training=gpt2_training,
        rnn_training=rnn_training,
    )
    output_md.write_text(report, encoding="utf-8")
    print(f"Wrote Markdown report to: {output_md}")


if __name__ == "__main__":
    main()
