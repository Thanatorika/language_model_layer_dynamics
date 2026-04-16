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

from rep_dynamics.model import resolve_device
from rep_dynamics.training import (
    build_hf_training_dataset,
    collate_lm_batch,
    prepare_training_config,
    split_dataset,
    run_training_loop,
    save_training_artifacts,
)
from transformers import AutoModelForCausalLM, AutoTokenizer


def compute_hf_lm_loss(*, model, input_ids, labels, attention_mask):
    outputs = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
    return outputs.loss


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune GPT-2 on the project training corpus.")
    parser.add_argument("--model-name", type=str, default="gpt2")
    parser.add_argument("--output-dir", type=str, default="outputs/training/gpt2_12l")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--max-steps", type=int, default=40)
    parser.add_argument("--sequence-length", type=int, default=96)
    parser.add_argument("--random-count", type=int, default=80)
    parser.add_argument("--repeats", type=int, default=20)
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

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name,
        local_files_only=args.local_files_only,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model_name,
        local_files_only=args.local_files_only,
    ).to(device)

    dataset = build_hf_training_dataset(tokenizer, config)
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
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )

    print(
        f"Fine-tuning GPT-2 on {device} with {len(train_dataset)} train chunks "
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
        loss_fn=compute_hf_lm_loss,
        eval_every=config.eval_every,
        early_stopping_patience=config.early_stopping_patience,
        early_stopping_min_delta=config.early_stopping_min_delta,
    )

    model.save_pretrained(config.output_dir)
    tokenizer.save_pretrained(config.output_dir)
    save_training_artifacts(
        output_dir=config.output_dir,
        model=model,
        tokenizer_info={
            "type": "huggingface",
            "model_name": args.model_name,
            "vocab_size": len(tokenizer),
        },
        history=history,
        extra_metadata={
            "model_family": "huggingface",
            "model_name": args.model_name,
            "saved_as_pretrained_dir": True,
            "train_chunks": len(train_dataset),
            "val_chunks": len(val_dataset),
        },
    )
    print(f"Saved GPT-2 checkpoint to: {config.output_dir}")


if __name__ == "__main__":
    main()
