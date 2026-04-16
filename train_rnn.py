from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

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

from rep_dynamics.model import CharTokenizer, StackedRecurrentLanguageModel, load_hf_tokenizer, resolve_device
from rep_dynamics.training import (
    build_training_dataset_for_tokenizer,
    collate_lm_batch,
    compute_rnn_lm_loss,
    prepare_training_config,
    split_dataset,
    run_training_loop,
    save_training_artifacts,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a stacked recurrent language model.")
    parser.add_argument("--output-dir", type=str, default="outputs/training/rnn_12l")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rnn-cell-type", type=str, default="gru", choices=["rnn", "gru", "lstm"])
    parser.add_argument("--rnn-num-layers", type=int, default=12)
    parser.add_argument("--rnn-hidden-size", type=int, default=256)
    parser.add_argument("--rnn-embedding-dim", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--max-steps", type=int, default=80)
    parser.add_argument("--sequence-length", type=int, default=96)
    parser.add_argument("--random-count", type=int, default=80)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--tokenizer-name-or-path", type=str, default="gpt2")
    parser.add_argument("--local-files-only", action="store_true")
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--eval-every", type=int, default=10)
    parser.add_argument("--early-stopping-patience", type=int, default=8)
    parser.add_argument("--early-stopping-min-delta", type=float, default=0.0)
    return parser.parse_args()


def resolve_output_dir(output_arg: str) -> Path:
    path = Path(output_arg)
    if path.is_absolute():
        return path
    if path.parts and path.parts[0] == "outputs":
        return ROOT / path
    return ROOT / "outputs" / path


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)
    config = prepare_training_config(
        resolve_output_dir(args.output_dir),
        seed=args.seed,
        device=device,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        max_steps=args.max_steps,
        sequence_length=args.sequence_length,
        random_count=args.random_count,
        repeats=args.repeats,
        local_files_only=args.local_files_only,
        val_fraction=args.val_fraction,
        eval_every=args.eval_every,
        early_stopping_patience=args.early_stopping_patience,
        early_stopping_min_delta=args.early_stopping_min_delta,
    )

    if args.tokenizer_name_or_path.lower() == "char":
        tokenizer = CharTokenizer()
    else:
        tokenizer = load_hf_tokenizer(
            args.tokenizer_name_or_path,
            local_files_only=args.local_files_only,
        )
    dataset = build_training_dataset_for_tokenizer(tokenizer, config)
    train_dataset, val_dataset = split_dataset(
        dataset,
        val_fraction=config.val_fraction,
        seed=config.seed,
    )
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        collate_fn=lambda batch: collate_lm_batch(batch, tokenizer.pad_token_id),
    )
    val_dataloader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        collate_fn=lambda batch: collate_lm_batch(batch, tokenizer.pad_token_id),
    )

    model = StackedRecurrentLanguageModel(
        vocab_size=(tokenizer.vocab_size if hasattr(tokenizer, "vocab_size") else len(tokenizer)),
        embedding_dim=args.rnn_embedding_dim,
        hidden_size=args.rnn_hidden_size,
        num_layers=args.rnn_num_layers,
        cell_type=args.rnn_cell_type,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )

    print(
        f"Training RNN on {device} with {len(train_dataset)} train chunks "
        f"and {len(val_dataset)} val chunks."
    )
    history = run_training_loop(
        model=model,
        train_dataloader=train_dataloader,
        val_dataloader=val_dataloader,
        optimizer=optimizer,
        device=device,
        max_steps=config.max_steps,
        grad_clip=config.grad_clip,
        loss_fn=compute_rnn_lm_loss,
        eval_every=config.eval_every,
        early_stopping_patience=config.early_stopping_patience,
        early_stopping_min_delta=config.early_stopping_min_delta,
    )

    checkpoint_path = save_training_artifacts(
        output_dir=config.output_dir,
        model=model,
        tokenizer_info={
            "type": "char" if isinstance(tokenizer, CharTokenizer) else "huggingface",
            "model_name": None if isinstance(tokenizer, CharTokenizer) else args.tokenizer_name_or_path,
            "vocab_size": (tokenizer.vocab_size if hasattr(tokenizer, "vocab_size") else len(tokenizer)),
        },
        history=history,
        extra_metadata={
            "model_family": "rnn",
            "model_name": "trained_rnn",
            "rnn_cell_type": args.rnn_cell_type,
            "rnn_num_layers": args.rnn_num_layers,
            "rnn_hidden_size": args.rnn_hidden_size,
            "rnn_embedding_dim": args.rnn_embedding_dim,
            "tokenizer_name_or_path": args.tokenizer_name_or_path,
            "sequence_length": args.sequence_length,
            "random_count": args.random_count,
            "repeats": args.repeats,
            "train_chunks": len(train_dataset),
            "val_chunks": len(val_dataset),
        },
    )
    print(f"Saved RNN checkpoint to: {checkpoint_path}")


if __name__ == "__main__":
    main()
