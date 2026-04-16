from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset, Subset

from .data import build_training_corpus
from .model import CharTokenizer, load_hf_tokenizer
from .utils import ensure_dir, save_json, set_global_seed


@dataclass
class TrainingConfig:
    output_dir: Path
    seed: int = 42
    device: str = "cpu"
    batch_size: int = 4
    learning_rate: float = 3e-4
    weight_decay: float = 0.0
    epochs: int = 1
    max_steps: int = 100
    sequence_length: int = 64
    random_sequence_length: int = 12
    random_count: int = 80
    repeats: int = 20
    grad_clip: float = 1.0
    local_files_only: bool = False
    val_fraction: float = 0.1
    eval_every: int = 10
    early_stopping_patience: int = 5
    early_stopping_min_delta: float = 0.0


class CausalTokenChunkDataset(Dataset):
    def __init__(self, token_ids: list[int], sequence_length: int) -> None:
        if len(token_ids) <= sequence_length:
            token_ids = token_ids + token_ids[: sequence_length + 1 - len(token_ids)]
        self.sequence_length = sequence_length
        self.examples: list[tuple[torch.Tensor, torch.Tensor]] = []
        for start in range(0, len(token_ids) - sequence_length - 1, sequence_length):
            chunk = token_ids[start : start + sequence_length + 1]
            input_ids = torch.tensor(chunk[:-1], dtype=torch.long)
            labels = torch.tensor(chunk[1:], dtype=torch.long)
            self.examples.append((input_ids, labels))
        if not self.examples:
            chunk = token_ids[: sequence_length + 1]
            self.examples.append(
                (
                    torch.tensor(chunk[:-1], dtype=torch.long),
                    torch.tensor(chunk[1:], dtype=torch.long),
                )
            )

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self.examples[idx]


def collate_lm_batch(
    batch: list[tuple[torch.Tensor, torch.Tensor]], pad_token_id: int
) -> dict[str, torch.Tensor]:
    max_len = max(item[0].shape[0] for item in batch)
    input_ids = torch.full((len(batch), max_len), pad_token_id, dtype=torch.long)
    labels = torch.full((len(batch), max_len), -100, dtype=torch.long)
    attention_mask = torch.zeros((len(batch), max_len), dtype=torch.long)

    for idx, (inputs, target) in enumerate(batch):
        length = inputs.shape[0]
        input_ids[idx, :length] = inputs
        labels[idx, :length] = target
        attention_mask[idx, :length] = 1
    return {
        "input_ids": input_ids,
        "labels": labels,
        "attention_mask": attention_mask,
    }


def build_char_training_dataset(config: TrainingConfig) -> tuple[CausalTokenChunkDataset, CharTokenizer]:
    tokenizer = CharTokenizer()
    corpus = build_training_corpus(
        seed=config.seed,
        random_sequence_length=config.random_sequence_length,
        random_count=config.random_count,
        repeats=config.repeats,
    )
    token_ids: list[int] = []
    for text in corpus:
        token_ids.extend(tokenizer.encode(text + "\n"))
    dataset = CausalTokenChunkDataset(token_ids, config.sequence_length)
    return dataset, tokenizer


def build_hf_training_dataset(
    tokenizer: Any,
    config: TrainingConfig,
) -> CausalTokenChunkDataset:
    corpus = build_training_corpus(
        seed=config.seed,
        random_sequence_length=config.random_sequence_length,
        random_count=config.random_count,
        repeats=config.repeats,
    )
    token_ids: list[int] = []
    for text in corpus:
        encoded = tokenizer(text + "\n", add_special_tokens=True)["input_ids"]
        token_ids.extend(encoded)
    return CausalTokenChunkDataset(token_ids, config.sequence_length)


def build_training_dataset_for_tokenizer(
    tokenizer: Any,
    config: TrainingConfig,
) -> CausalTokenChunkDataset:
    if isinstance(tokenizer, CharTokenizer):
        token_ids: list[int] = []
        corpus = build_training_corpus(
            seed=config.seed,
            random_sequence_length=config.random_sequence_length,
            random_count=config.random_count,
            repeats=config.repeats,
        )
        for text in corpus:
            token_ids.extend(tokenizer.encode(text + "\n"))
        return CausalTokenChunkDataset(token_ids, config.sequence_length)
    return build_hf_training_dataset(tokenizer, config)


def compute_rnn_lm_loss(
    *,
    model: nn.Module,
    input_ids: torch.Tensor,
    labels: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    outputs = model(input_ids=input_ids, attention_mask=attention_mask)
    logits = outputs["logits"]
    return F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]),
        labels.reshape(-1),
        ignore_index=-100,
    )


def save_training_artifacts(
    *,
    output_dir: Path,
    model: nn.Module,
    tokenizer_info: dict[str, Any],
    history: list[dict[str, float]],
    extra_metadata: dict[str, Any],
) -> Path:
    ensure_dir(output_dir)
    checkpoint_path = output_dir / "checkpoint.pt"
    torch.save({"model_state_dict": model.state_dict()}, checkpoint_path)
    save_json(
        {
            "history": history,
            "tokenizer": tokenizer_info,
            **extra_metadata,
        },
        output_dir / "training_summary.json",
    )
    return checkpoint_path


def split_dataset(
    dataset: Dataset,
    *,
    val_fraction: float,
    seed: int,
) -> tuple[Dataset, Dataset]:
    if val_fraction <= 0.0:
        return dataset, Subset(dataset, [])
    size = len(dataset)
    indices = np.arange(size)
    rng = np.random.default_rng(seed)
    rng.shuffle(indices)
    val_size = max(1, int(size * val_fraction))
    val_indices = indices[:val_size].tolist()
    train_indices = indices[val_size:].tolist()
    if not train_indices:
        train_indices = val_indices
        val_indices = []
    return Subset(dataset, train_indices), Subset(dataset, val_indices)


@torch.no_grad()
def evaluate_loss(
    *,
    model: nn.Module,
    dataloader: DataLoader,
    device: str,
    loss_fn: Any,
) -> float | None:
    if len(dataloader) == 0:
        return None
    model.eval()
    losses: list[float] = []
    for batch in dataloader:
        batch = {key: value.to(device) for key, value in batch.items()}
        loss = loss_fn(
            model=model,
            input_ids=batch["input_ids"],
            labels=batch["labels"],
            attention_mask=batch["attention_mask"],
        )
        losses.append(float(loss.item()))
    return float(np.mean(losses)) if losses else None


def run_training_loop(
    *,
    model: nn.Module,
    train_dataloader: DataLoader,
    val_dataloader: DataLoader | None,
    optimizer: torch.optim.Optimizer,
    device: str,
    max_steps: int,
    grad_clip: float,
    loss_fn: Any,
    eval_every: int = 10,
    early_stopping_patience: int = 5,
    early_stopping_min_delta: float = 0.0,
) -> list[dict[str, float]]:
    history: list[dict[str, float]] = []
    global_step = 0
    model.train()
    best_val_loss = float("inf")
    best_state_dict: dict[str, torch.Tensor] | None = None
    patience_counter = 0

    while global_step < max_steps:
        for batch in train_dataloader:
            if global_step >= max_steps:
                break
            batch = {key: value.to(device) for key, value in batch.items()}
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(
                model=model,
                input_ids=batch["input_ids"],
                labels=batch["labels"],
                attention_mask=batch["attention_mask"],
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

            global_step += 1
            record: dict[str, float] = {"step": float(global_step), "train_loss": float(loss.item())}
            history.append(record)
            if global_step % 10 == 0 or global_step == 1 or global_step == max_steps:
                print(f"step={global_step:04d} loss={loss.item():.4f}")

            should_eval = (
                val_dataloader is not None
                and len(val_dataloader) > 0
                and (global_step % eval_every == 0 or global_step == max_steps)
            )
            if should_eval:
                val_loss = evaluate_loss(
                    model=model,
                    dataloader=val_dataloader,
                    device=device,
                    loss_fn=loss_fn,
                )
                model.train()
                if val_loss is not None:
                    record["val_loss"] = val_loss
                    print(f"           val_loss={val_loss:.4f}")
                    if val_loss < best_val_loss - early_stopping_min_delta:
                        best_val_loss = val_loss
                        best_state_dict = {
                            key: value.detach().cpu().clone()
                            for key, value in model.state_dict().items()
                        }
                        patience_counter = 0
                    else:
                        patience_counter += 1
                        if patience_counter >= early_stopping_patience:
                            print("Early stopping triggered.")
                            global_step = max_steps
                            break

    model.eval()
    if best_state_dict is not None:
        model.load_state_dict(best_state_dict)
    return history


def prepare_training_config(output_dir: Path, **kwargs: Any) -> TrainingConfig:
    config = TrainingConfig(output_dir=output_dir, **kwargs)
    ensure_dir(config.output_dir)
    set_global_seed(config.seed)
    return config
