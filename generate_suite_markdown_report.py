from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def resolve_path(path_str: str) -> Path:
    path = Path(path_str)
    if path.is_absolute():
        return path
    if path.parts and path.parts[0] == "outputs":
        return ROOT / path
    return ROOT / "outputs" / path


def relpath(from_file: Path, to_path: Path) -> str:
    return os.path.relpath(to_path, start=from_file.parent)


def collect_runs(suite_dir: Path) -> dict[str, dict]:
    runs_dir = suite_dir / "runs"
    runs: dict[str, dict] = {}
    for run_dir in sorted(runs_dir.iterdir()):
        if not run_dir.is_dir():
            continue
        summaries_dir = run_dir / "summaries"
        metadata_path = summaries_dir / "run_metadata.json"
        aggregate_path = summaries_dir / "aggregate_metrics.json"
        if not metadata_path.exists() or not aggregate_path.exists():
            continue
        runs[run_dir.name] = {
            "label": run_dir.name,
            "run_dir": run_dir,
            "metadata": load_json(metadata_path),
            "aggregate": load_json(aggregate_path),
        }
    return runs


def model_table(runs: dict[str, dict]) -> str:
    lines = [
        "| Label | Model | Adapter | Layers | Device | Samples/category |",
        "|---|---|---|---:|---|---:|",
    ]
    for label, payload in runs.items():
        meta = payload["metadata"]
        lines.append(
            f"| {label} | {meta['model_name']} | {meta['architecture_name']} | "
            f"{meta['expected_num_layers']} | {meta['device']} | {meta['max_samples_per_category']} |"
        )
    return "\n".join(lines)


def layer_count(run: dict) -> int:
    return max(int(run["metadata"]["expected_num_layers"]), 1)


def aggregate_metric_table(runs: dict[str, dict]) -> str:
    ordered_labels = list(runs.keys())
    lines = [
        "| Category | Metric | " + " | ".join(ordered_labels) + " |",
        "|---|---|" + "---:|" * len(ordered_labels),
    ]
    metrics = [
        ("mean_trajectory_length", "Trajectory length"),
        ("mean_normalized_trajectory_length", "Normalized trajectory length"),
        ("mean_curvature", "Curvature"),
        ("mean_normalized_curvature", "Normalized curvature"),
        ("mean_step_norm", "Mean step norm"),
    ]
    for category in ["normal_text", "reasoning", "random_words"]:
        for key, label in metrics:
            values = []
            for run in runs.values():
                values.append(f"{run['aggregate'][category][key]:.4f}")
            lines.append(f"| {category} | {label} | " + " | ".join(values) + " |")
    return "\n".join(lines)


def depth_adjusted_metric_table(runs: dict[str, dict]) -> str:
    ordered_labels = list(runs.keys())
    lines = [
        "| Category | Metric | " + " | ".join(ordered_labels) + " |",
        "|---|---|" + "---:|" * len(ordered_labels),
    ]
    for category in ["normal_text", "reasoning", "random_words"]:
        raw_values = []
        normalized_values = []
        curvature_values = []
        normalized_curvature_values = []
        for run in runs.values():
            aggregate = run["aggregate"][category]
            depth = layer_count(run)
            raw_values.append(f"{aggregate['mean_trajectory_length'] / depth:.4f}")
            normalized_values.append(
                f"{aggregate['mean_normalized_trajectory_length'] / depth:.4f}"
            )
            curvature_values.append(f"{aggregate['mean_curvature']:.4f}")
            normalized_curvature_values.append(
                f"{aggregate['mean_normalized_curvature']:.4f}"
            )
        lines.append(
            f"| {category} | Trajectory length per layer step | "
            + " | ".join(raw_values)
            + " |"
        )
        lines.append(
            f"| {category} | Normalized trajectory length per layer step | "
            + " | ".join(normalized_values)
            + " |"
        )
        lines.append(
            f"| {category} | Curvature | " + " | ".join(curvature_values) + " |"
        )
        lines.append(
            f"| {category} | Normalized curvature | "
            + " | ".join(normalized_curvature_values)
            + " |"
        )
    return "\n".join(lines)


def last_layer_geometry_table(runs: dict[str, dict]) -> str:
    ordered_labels = list(runs.keys())
    lines = [
        "| Category | Metric | " + " | ".join(ordered_labels) + " |",
        "|---|---|" + "---:|" * len(ordered_labels),
    ]
    for category in ["normal_text", "reasoning", "random_words"]:
        pc1_values = []
        id_values = []
        norm_values = []
        for run in runs.values():
            pooled_last = run["aggregate"][category]["pooled_layer_geometry"][-1]
            pc1_values.append(f"{pooled_last['explained_variance_ratio'][0]:.4f}")
            id_values.append(f"{pooled_last['intrinsic_dimensionality']:.4f}")
            norm_values.append(f"{pooled_last['mean_token_norm']:.4f}")
        lines.append(f"| {category} | Last-layer pooled PC1 | " + " | ".join(pc1_values) + " |")
        lines.append(
            f"| {category} | Last-layer pooled intrinsic dimensionality | "
            + " | ".join(id_values)
            + " |"
        )
        lines.append(
            f"| {category} | Last-layer pooled mean token norm | "
            + " | ".join(norm_values)
            + " |"
        )
    return "\n".join(lines)


def build_takeaways(runs: dict[str, dict]) -> list[str]:
    labels = list(runs.keys())
    takeaways: list[str] = []
    for category in ["normal_text", "reasoning", "random_words"]:
        raw_total_rank = sorted(
            labels,
            key=lambda label: runs[label]["aggregate"][category]["mean_trajectory_length"],
            reverse=True,
        )
        raw_per_step_rank = sorted(
            labels,
            key=lambda label: (
                runs[label]["aggregate"][category]["mean_trajectory_length"] / layer_count(runs[label])
            ),
            reverse=True,
        )
        normalized_rank = sorted(
            labels,
            key=lambda label: (
                runs[label]["aggregate"][category]["mean_normalized_trajectory_length"]
                / layer_count(runs[label])
            ),
            reverse=True,
        )
        curvature_rank = sorted(
            labels,
            key=lambda label: runs[label]["aggregate"][category]["mean_curvature"],
            reverse=True,
        )
        takeaways.append(
            f"For `{category}`, total trajectory length is highest for `{raw_total_rank[0]}` "
            f"({runs[raw_total_rank[0]]['aggregate'][category]['mean_trajectory_length']:.1f}) "
            f"and lowest for `{raw_total_rank[-1]}` "
            f"({runs[raw_total_rank[-1]]['aggregate'][category]['mean_trajectory_length']:.1f}), "
            "but that total is depth-sensitive."
        )
        takeaways.append(
            f"For `{category}`, depth-adjusted trajectory length per layer step is highest for `{raw_per_step_rank[0]}` "
            f"({runs[raw_per_step_rank[0]]['aggregate'][category]['mean_trajectory_length'] / layer_count(runs[raw_per_step_rank[0]]):.2f})."
        )
        takeaways.append(
            f"For `{category}`, normalized trajectory length is highest for `{normalized_rank[0]}` "
            f"({runs[normalized_rank[0]]['aggregate'][category]['mean_normalized_trajectory_length'] / layer_count(runs[normalized_rank[0]]):.2f} per layer step), "
            "which indicates the strongest direction-changing path after removing vector magnitude and accounting for depth."
        )
        takeaways.append(
            f"For `{category}`, curvature is highest for `{curvature_rank[0]}` "
            f"({runs[curvature_rank[0]]['aggregate'][category]['mean_curvature']:.2f}) "
            f"and lowest for `{curvature_rank[-1]}` "
            f"({runs[curvature_rank[-1]]['aggregate'][category]['mean_curvature']:.2f})."
        )
    return takeaways


def comparison_links(output_md: Path, suite_dir: Path) -> list[str]:
    links: list[str] = []
    comparisons_dir = suite_dir / "comparisons"
    for comparison_dir in sorted(comparisons_dir.iterdir()):
        if not comparison_dir.is_dir():
            continue
        report_path = comparison_dir / "comparison_report.md"
        if report_path.exists():
            links.append(f"- [{comparison_dir.name}]({relpath(output_md, report_path)})")
    return links


def figure_section_lines(output_md: Path, suite_dir: Path) -> list[str]:
    lines: list[str] = []
    figures = [
        (
            "gpt2 vs gpt2-large",
            suite_dir / "comparisons" / "gpt2_vs_gpt2_large",
        ),
        (
            "gpt2 vs llama",
            suite_dir / "comparisons" / "gpt2_vs_llama",
        ),
        (
            "gpt2 vs qwen",
            suite_dir / "comparisons" / "gpt2_vs_qwen",
        ),
    ]
    for title, comparison_dir in figures:
        if not comparison_dir.exists():
            continue
        lines.append(f"## {title}")
        lines.append("")
        for category in ["normal_text", "reasoning", "random_words"]:
            layerwise = comparison_dir / f"{category}_layerwise_comparison.png"
            pooled = comparison_dir / f"{category}_pooled_geometry_comparison.png"
            cka = comparison_dir / f"{category}_cka_heatmap.png"
            if layerwise.exists():
                lines.append(
                    f"![{title} {category} layerwise]({relpath(output_md, layerwise)})"
                )
                lines.append("")
            if pooled.exists():
                lines.append(
                    f"![{title} {category} pooled]({relpath(output_md, pooled)})"
                )
                lines.append("")
            if cka.exists():
                lines.append(
                    f"![{title} {category} cka]({relpath(output_md, cka)})"
                )
                lines.append("")
    return lines


def build_report(output_md: Path, suite_dir: Path, runs: dict[str, dict]) -> str:
    lines: list[str] = []
    lines.append("# Pretrained Transformer Geometry Suite")
    lines.append("")
    lines.append("## Executive Summary")
    lines.append("")
    summary_lines = [
        "This report summarizes a zero-shot representation-analysis suite over four pretrained decoder-only language models run on the same CUDA pipeline: GPT-2, GPT-2 large, a Llama-family model, and Qwen.",
        "All runs use the same prompt pool with 10 samples each for normal text, reasoning prompts, and random word sequences, and all metrics are computed from the same hidden-state extraction, PCA, trajectory, pooled-geometry, and CKA code paths.",
        "The resulting artifact is meant to be easy to reuse for slides or notes: it combines setup, cross-model metric tables, pooled last-layer geometry summaries, and direct links to all pairwise comparison figures.",
    ]
    for item in summary_lines:
        lines.append(f"- {item}")
    lines.append("")

    lines.append("## Setup")
    lines.append("")
    lines.append(model_table(runs))
    lines.append("")
    lines.append(
        "Notes: the `llama` slot is filled by `TinyLlama/TinyLlama-1.1B-Chat-v1.0`, which is an open Llama-family model that can be downloaded without the access gate on official Meta checkpoints."
    )
    lines.append("")

    lines.append("## What The Metrics Mean")
    lines.append("")
    metric_notes = [
        "`trajectory length` is the total layer-to-layer path length traced by the final-token representation.",
        "`normalized trajectory length` recomputes that path after dividing each layer vector by its norm, so it emphasizes direction changes more than scale.",
        "`curvature` measures how sharply the trajectory keeps turning across layers.",
        "`mean token norm` is the average L2 norm of the token vectors inside a layer; it tracks representation magnitude rather than token similarity.",
        "`last-layer pooled PC1` and `last-layer pooled intrinsic dimensionality` summarize how compressed or anisotropic the full token cloud is once prompts from the same category are pooled together.",
    ]
    for note in metric_notes:
        lines.append(f"- {note}")
    lines.append("")

    lines.append("## Aggregate Dynamics")
    lines.append("")
    lines.append(aggregate_metric_table(runs))
    lines.append("")
    lines.append(
        "Depth caution: the total trajectory-length rows above are descriptive, but they scale with both representation magnitude and the number of layer-to-layer transitions."
    )
    lines.append("")

    lines.append("## Depth-Adjusted Dynamics")
    lines.append("")
    lines.append(depth_adjusted_metric_table(runs))
    lines.append("")
    lines.append(
        "For cross-model comparisons with different depths, the depth-adjusted rows above are the safer headline metrics. "
        "Curvature is already averaged over local turns, so it does not need another division by layer count."
    )
    lines.append("")

    lines.append("## Last-Layer Pooled Geometry")
    lines.append("")
    lines.append(last_layer_geometry_table(runs))
    lines.append("")

    lines.append("## High-Level Takeaways")
    lines.append("")
    for takeaway in build_takeaways(runs):
        lines.append(f"- {takeaway}")
    lines.append("")

    lines.append("## Pairwise Comparison Reports")
    lines.append("")
    lines.extend(comparison_links(output_md, suite_dir))
    lines.append("")

    lines.extend(figure_section_lines(output_md, suite_dir))

    lines.append("## Caveats")
    lines.append("")
    caveats = [
        "This is a cross-model comparison, not a parameter-matched experiment: the models differ in depth, tokenizer family, parameter count, and training corpus.",
        "The Llama-family slot uses TinyLlama rather than an official Meta checkpoint because the official weights are gated on Hugging Face.",
        "Current CKA is computed from saved 2D PCA projections rather than full hidden-state matrices, so it is useful as a presentation summary but not the strongest possible similarity metric.",
    ]
    for caveat in caveats:
        lines.append(f"- {caveat}")
    lines.append("")

    lines.append("## Reuse")
    lines.append("")
    reuse_lines = [
        "This file is generated automatically and can be edited directly.",
        "All image links are relative, so the report stays portable inside the repository.",
        "You can regenerate it with `python generate_suite_markdown_report.py` after running a new suite.",
    ]
    for item in reuse_lines:
        lines.append(f"- {item}")
    lines.append("")
    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate a presentation-friendly Markdown report for a pretrained model suite."
    )
    parser.add_argument(
        "--suite-dir",
        type=str,
        default="outputs/suites/pretrained_hf_suite_20260413_stable",
    )
    parser.add_argument(
        "--output-md",
        type=str,
        default="outputs/reports/pretrained_hf_suite_20260413_stable_report.md",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    suite_dir = resolve_path(args.suite_dir)
    output_md = resolve_path(args.output_md)
    runs = collect_runs(suite_dir)
    if not runs:
        raise RuntimeError(f"No completed runs found under {suite_dir}")
    output_md.parent.mkdir(parents=True, exist_ok=True)
    report = build_report(output_md, suite_dir, runs)
    output_md.write_text(report, encoding="utf-8")
    print(f"Wrote suite markdown report to: {output_md}")


if __name__ == "__main__":
    main()
