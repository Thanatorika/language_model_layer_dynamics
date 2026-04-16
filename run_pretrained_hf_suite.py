from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from rep_dynamics.utils import ensure_dir


DEFAULT_MODELS: list[tuple[str, str]] = [
    ("gpt2", "gpt2"),
    ("gpt2_large", "gpt2-large"),
    ("tinyllama_1_1b", "TinyLlama/TinyLlama-1.1B-Chat-v1.0"),
    ("qwen_2_5_3b", "Qwen/Qwen2.5-3B"),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the hidden-state analysis pipeline for a suite of pretrained Hugging Face models."
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="suites/pretrained_hf_suite",
        help="Root directory under outputs/ where run artifacts and comparison reports are stored.",
    )
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-samples-per-category", type=int, default=10)
    parser.add_argument("--random-sequence-length", type=int, default=16)
    parser.add_argument("--torch-dtype", type=str, default="float16")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument(
        "--models",
        nargs="*",
        default=None,
        help=(
            "Optional model overrides in label=model_name format. "
            "Example: gpt2=gpt2 qwen=Qwen/Qwen2.5-1.5B"
        ),
    )
    parser.add_argument(
        "--baseline-label",
        type=str,
        default="gpt2",
        help="Which successful run to treat as the pairwise comparison baseline.",
    )
    return parser.parse_args()


def resolve_output_dir(output_arg: str) -> Path:
    path = Path(output_arg)
    if path.is_absolute():
        return path
    if path.parts and path.parts[0] == "outputs":
        return ROOT / path
    return ROOT / "outputs" / path


def parse_models(model_args: list[str] | None) -> list[tuple[str, str]]:
    if not model_args:
        return list(DEFAULT_MODELS)

    parsed: list[tuple[str, str]] = []
    for item in model_args:
        if "=" not in item:
            raise ValueError(
                f"Invalid model override '{item}'. Expected label=model_name syntax."
            )
        label, model_name = item.split("=", maxsplit=1)
        parsed.append((label.strip(), model_name.strip()))
    return parsed


def run_command(cmd: list[str], log_path: Path) -> tuple[bool, str]:
    ensure_dir(log_path.parent)
    completed = subprocess.run(
        cmd,
        cwd=ROOT,
        text=True,
        capture_output=True,
    )
    combined_output = "\n".join(
        part for part in [completed.stdout.strip(), completed.stderr.strip()] if part
    )
    log_path.write_text(combined_output + ("\n" if combined_output else ""), encoding="utf-8")
    return completed.returncode == 0, combined_output


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_run_aggregate(run_dir: Path) -> tuple[dict, dict]:
    summaries_dir = run_dir / "summaries"
    return (
        load_json(summaries_dir / "run_metadata.json"),
        load_json(summaries_dir / "aggregate_metrics.json"),
    )


def has_completed_run(run_dir: Path) -> bool:
    summaries_dir = run_dir / "summaries"
    return (summaries_dir / "aggregate_metrics.json").exists() and (
        summaries_dir / "run_metadata.json"
    ).exists()


def build_suite_report(
    *,
    output_dir: Path,
    model_specs: list[tuple[str, str]],
    successful_runs: dict[str, Path],
    failed_runs: dict[str, dict[str, str]],
    baseline_label: str,
) -> Path:
    report_path = output_dir / "suite_report.md"
    lines: list[str] = []
    lines.append("# Pretrained Hugging Face Suite Report")
    lines.append("")
    lines.append("## Configuration")
    lines.append("")
    for label, model_name in model_specs:
        status = "completed" if label in successful_runs else "failed"
        lines.append(f"- `{label}` -> `{model_name}` ({status})")
    lines.append("")

    if failed_runs:
        lines.append("## Failed Runs")
        lines.append("")
        for label, payload in failed_runs.items():
            lines.append(f"- `{label}`: {payload['error']}")
        lines.append("")

    if successful_runs:
        lines.append("## Aggregate Metrics")
        lines.append("")
        category_metric_rows: list[tuple[str, str, list[str]]] = []
        metrics = [
            ("mean_trajectory_length", "Total trajectory length"),
            ("mean_step_norm", "Trajectory length per layer step"),
            ("mean_normalized_trajectory_length", "Total normalized trajectory length"),
            ("mean_curvature", "Curvature"),
            ("mean_normalized_curvature", "Normalized curvature"),
        ]
        ordered_labels = [label for label, _ in model_specs if label in successful_runs]
        cached_runs = {label: load_run_aggregate(successful_runs[label]) for label in ordered_labels}
        for category in ["normal_text", "reasoning", "random_words"]:
            for metric_key, metric_label in metrics:
                values: list[str] = []
                for label in ordered_labels:
                    _metadata, aggregate = cached_runs[label]
                    metric_value = aggregate[category][metric_key]
                    values.append(f"{metric_value:.4f}")
                category_metric_rows.append((category, metric_label, values))
            normalized_per_step_values: list[str] = []
            for label in ordered_labels:
                metadata, aggregate = cached_runs[label]
                depth = max(int(metadata["expected_num_layers"]), 1)
                metric_value = aggregate[category]["mean_normalized_trajectory_length"] / depth
                normalized_per_step_values.append(f"{metric_value:.4f}")
            category_metric_rows.append(
                (
                    category,
                    "Normalized trajectory length per layer step",
                    normalized_per_step_values,
                )
            )

        header = "| Category | Metric | " + " | ".join(ordered_labels) + " |"
        divider = "|---|---|" + "---:|" * len(ordered_labels)
        lines.append(header)
        lines.append(divider)
        for category, metric_label, values in category_metric_rows:
            lines.append(f"| {category} | {metric_label} | " + " | ".join(values) + " |")
        lines.append("")
        lines.append(
            "Depth note: total trajectory length scales with both representation magnitude and the number of layer-to-layer transitions. "
            "For cross-model comparisons with different depths, `Trajectory length per layer step`, `Normalized trajectory length per layer step`, and `Curvature` are the safer headline metrics."
        )
        lines.append("")

        lines.append("## How To Read The Headline Metrics")
        lines.append("")
        lines.append(
            "- `Trajectory length per layer step` is the average amount the final-token representation moves from one layer to the next. "
            "In practice, it is a proxy for how much work each layer is doing. Higher values can indicate stronger context integration or more active depth usage, "
            "while very low values can suggest underused depth or layer collapse. If this metric looks too low, potential improvement directions include harder long-context or multi-step training data, "
            "layer-wise auxiliary objectives, or interventions that reduce representation collapse. If it looks too high and unstable, stronger normalization, residual scaling, or smoother fine-tuning may help."
        )
        lines.append(
            "- `Normalized trajectory length per layer step` removes part of the hidden-state magnitude effect and focuses on how much the representation changes direction per layer. "
            "It is a better cross-model proxy for staged re-encoding, layer specialization, and multi-step reasoning style computation. Higher values can mean the model is reparameterizing the state more aggressively, "
            "which may help reasoning and compositional tasks, but can also signal noisier updates. Potential improvement directions include more reasoning-heavy or algorithmic training data, objectives that encourage useful layer diversity, "
            "or consistency regularization if the path becomes too erratic."
        )
        lines.append(
            "- `Curvature` measures how much the trajectory keeps turning instead of following one stable direction. It is best read as a proxy for multi-stage processing. "
            "Moderately higher curvature on harder inputs can be consistent with staged reasoning or reorganization, while uniformly high curvature can also indicate instability or sensitivity to off-distribution inputs. "
            "Potential improvement directions depend on the goal: structured chain-of-thought or curriculum data can encourage useful staged computation, whereas stronger norm control, smoothing regularization, and robustness training can reduce unproductive turning."
        )
        lines.append(
            "- None of these metrics is a task-performance score by itself. They are internal-geometry diagnostics that are most useful when read together with downstream evaluations such as perplexity, reasoning accuracy, or robustness tests."
        )
        lines.append("")

        if baseline_label in successful_runs:
            lines.append("## Pairwise Comparisons")
            lines.append("")
            for label in ordered_labels:
                if label == baseline_label:
                    continue
                relative = Path("comparisons") / f"{baseline_label}_vs_{label}" / "comparison_report.md"
                lines.append(f"- `{baseline_label}` vs `{label}`: `{relative.as_posix()}`")
            lines.append("")

    report_path.write_text("\n".join(lines), encoding="utf-8")
    return report_path


def main() -> None:
    args = parse_args()
    output_dir = resolve_output_dir(args.output_dir)
    runs_dir = output_dir / "runs"
    comparisons_dir = output_dir / "comparisons"
    logs_dir = output_dir / "logs"
    ensure_dir(runs_dir)
    ensure_dir(comparisons_dir)
    ensure_dir(logs_dir)

    model_specs = parse_models(args.models)
    successful_runs: dict[str, Path] = {}
    failed_runs: dict[str, dict[str, str]] = {}

    for label, model_name in model_specs:
        run_dir = runs_dir / label
        if has_completed_run(run_dir):
            successful_runs[label] = run_dir
            print("=" * 80)
            print(f"Reusing completed run for {label} ({model_name})")
            continue

        cmd = [
            sys.executable,
            "main.py",
            "--model-family",
            "huggingface",
            "--model-name",
            model_name,
            "--device",
            args.device,
            "--seed",
            str(args.seed),
            "--max-samples-per-category",
            str(args.max_samples_per_category),
            "--random-sequence-length",
            str(args.random_sequence_length),
            "--output-dir",
            str(run_dir),
        ]
        if args.torch_dtype:
            cmd.extend(["--torch-dtype", args.torch_dtype])
        if args.local_files_only:
            cmd.append("--local-files-only")

        print("=" * 80)
        print(f"Running analysis for {label} ({model_name})")
        ok, output = run_command(cmd, logs_dir / f"{label}.log")
        if ok:
            successful_runs[label] = run_dir
            print(f"Completed {label}. Outputs: {run_dir}")
        else:
            failed_runs[label] = {
                "model_name": model_name,
                "error": output.splitlines()[-1] if output else "Unknown failure.",
            }
            print(f"Failed {label}. See log: {logs_dir / f'{label}.log'}")

    baseline_label = args.baseline_label
    if baseline_label in successful_runs:
        baseline_run = successful_runs[baseline_label]
        for label, run_dir in successful_runs.items():
            if label == baseline_label:
                continue
            cmd = [
                sys.executable,
                "compare_runs.py",
                "--run-a",
                str(baseline_run),
                "--run-b",
                str(run_dir),
                "--output-dir",
                str(comparisons_dir / f"{baseline_label}_vs_{label}"),
            ]
            print("=" * 80)
            print(f"Comparing {baseline_label} vs {label}")
            ok, _ = run_command(cmd, logs_dir / f"compare_{baseline_label}_vs_{label}.log")
            if not ok:
                failed_runs[f"compare_{baseline_label}_vs_{label}"] = {
                    "model_name": f"{baseline_label} vs {label}",
                    "error": "Comparison command failed. See comparison log for details.",
                }

    report_path = build_suite_report(
        output_dir=output_dir,
        model_specs=model_specs,
        successful_runs=successful_runs,
        failed_runs=failed_runs,
        baseline_label=baseline_label,
    )
    print("=" * 80)
    print(f"Wrote suite report to: {report_path}")


if __name__ == "__main__":
    main()
