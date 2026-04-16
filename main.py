from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

LOCAL_CACHE_DIR = ROOT / ".cache"
HF_CACHE_DIR = LOCAL_CACHE_DIR / "huggingface"
MPL_CACHE_DIR = LOCAL_CACHE_DIR / "matplotlib"

HF_CACHE_DIR.mkdir(parents=True, exist_ok=True)
MPL_CACHE_DIR.mkdir(parents=True, exist_ok=True)

os.environ.setdefault("HF_HOME", str(HF_CACHE_DIR))
os.environ.setdefault("MPLCONFIGDIR", str(MPL_CACHE_DIR))

from rep_dynamics.config import ExperimentConfig
from rep_dynamics.model import load_model_bundle, resolve_device
from rep_dynamics.pipeline import run_pipeline
from rep_dynamics.utils import ensure_dir


def resolve_output_dir(output_dir_arg: str) -> Path:
    requested = Path(output_dir_arg)
    base_output_root = ROOT / "outputs"

    if requested.is_absolute():
        return requested
    if requested == Path("outputs"):
        return base_output_root
    if requested.parts and requested.parts[0] == "outputs":
        return ROOT / requested
    return base_output_root / requested


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze transformer hidden-state geometry and dynamics."
    )
    parser.add_argument(
        "--model-family",
        type=str,
        default="huggingface",
        choices=["huggingface", "rnn"],
    )
    parser.add_argument("--model-name", type=str, default="gpt2")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-samples-per-category", type=int, default=3)
    parser.add_argument("--random-sequence-length", type=int, default=12)
    parser.add_argument("--output-dir", type=str, default="outputs")
    parser.add_argument("--torch-dtype", type=str, default=None)
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--rnn-cell-type", type=str, default="gru", choices=["rnn", "gru", "lstm"])
    parser.add_argument("--rnn-num-layers", type=int, default=6)
    parser.add_argument("--rnn-hidden-size", type=int, default=512)
    parser.add_argument("--rnn-embedding-dim", type=int, default=256)
    parser.add_argument("--rnn-checkpoint-path", type=str, default=None)
    parser.add_argument("--rnn-tokenizer-name-or-path", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = ExperimentConfig(
        model_family=args.model_family,
        model_name=args.model_name,
        device=args.device,
        seed=args.seed,
        max_samples_per_category=args.max_samples_per_category,
        random_sequence_length=args.random_sequence_length,
        output_dir=resolve_output_dir(args.output_dir),
        torch_dtype=args.torch_dtype,
        local_files_only=args.local_files_only,
        rnn_cell_type=args.rnn_cell_type,
        rnn_num_layers=args.rnn_num_layers,
        rnn_hidden_size=args.rnn_hidden_size,
        rnn_embedding_dim=args.rnn_embedding_dim,
        rnn_checkpoint_path=Path(args.rnn_checkpoint_path) if args.rnn_checkpoint_path else None,
        rnn_tokenizer_name_or_path=args.rnn_tokenizer_name_or_path,
    )

    ensure_dir(config.output_dir)
    device = resolve_device(config.device)
    print(f"Using device: {device}")
    print(f"Loading model family: {config.model_family}")
    print(f"Loading model: {config.model_name}")

    bundle = load_model_bundle(
        model_family=config.model_family,
        model_name=config.model_name,
        device=device,
        torch_dtype=config.torch_dtype,
        local_files_only=config.local_files_only,
        rnn_hidden_size=config.rnn_hidden_size,
        rnn_embedding_dim=config.rnn_embedding_dim,
        rnn_num_layers=config.rnn_num_layers,
        rnn_cell_type=config.rnn_cell_type,
        rnn_checkpoint_path=(
            str(config.rnn_checkpoint_path) if config.rnn_checkpoint_path is not None else None
        ),
        rnn_tokenizer_name_or_path=config.rnn_tokenizer_name_or_path,
    )
    run_pipeline(bundle=bundle, device=device, config=config)


if __name__ == "__main__":
    main()
