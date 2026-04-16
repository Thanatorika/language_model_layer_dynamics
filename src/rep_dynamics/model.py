from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch import nn
from transformers import AutoModelForCausalLM, AutoTokenizer


def resolve_device(requested_device: str) -> str:
    if requested_device == "cuda" and torch.cuda.is_available():
        return "cuda"
    return "cpu"


@dataclass
class ExtractionSpec:
    architecture_name: str
    embedding_module: nn.Module
    sequence_modules: list[nn.Module]

    @property
    def expected_num_layers(self) -> int:
        return len(self.sequence_modules)


@dataclass
class ModelBundle:
    model: nn.Module
    tokenizer: Any
    extraction_spec: ExtractionSpec
    model_family: str
    model_name: str


class CharTokenizer:
    def __init__(self) -> None:
        base_chars = [chr(i) for i in range(32, 127)] + ["\n", "\t"]
        self.pad_token_id = 0
        self.unk_token_id = 1
        self.bos_token_id = 2
        self.eos_token_id = 3
        self._char_to_id = {char: idx + 4 for idx, char in enumerate(base_chars)}
        self.vocab_size = len(self._char_to_id) + 4

    def encode(self, text: str) -> list[int]:
        tokens = [self.bos_token_id]
        tokens.extend(self._char_to_id.get(char, self.unk_token_id) for char in text)
        tokens.append(self.eos_token_id)
        return tokens

    def __call__(self, text: str, return_tensors: str = "pt") -> dict[str, torch.Tensor]:
        token_ids = self.encode(text)
        input_ids = torch.tensor([token_ids], dtype=torch.long)
        attention_mask = torch.ones_like(input_ids)
        if return_tensors != "pt":
            raise ValueError("CharTokenizer currently supports only return_tensors='pt'.")
        return {"input_ids": input_ids, "attention_mask": attention_mask}


def load_hf_tokenizer(tokenizer_name_or_path: str, local_files_only: bool = False) -> Any:
    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_name_or_path,
        local_files_only=local_files_only,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


class StackedRecurrentLanguageModel(nn.Module):
    def __init__(
        self,
        *,
        vocab_size: int,
        embedding_dim: int,
        hidden_size: int,
        num_layers: int,
        cell_type: str,
    ) -> None:
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.recurrent_layers = nn.ModuleList()
        self.cell_type = cell_type.lower()

        if self.cell_type not in {"rnn", "gru", "lstm"}:
            raise ValueError("rnn_cell_type must be one of: rnn, gru, lstm.")

        for idx in range(num_layers):
            input_size = embedding_dim if idx == 0 else hidden_size
            if self.cell_type == "rnn":
                layer = nn.RNN(input_size, hidden_size, batch_first=True)
            elif self.cell_type == "gru":
                layer = nn.GRU(input_size, hidden_size, batch_first=True)
            else:
                layer = nn.LSTM(input_size, hidden_size, batch_first=True)
            self.recurrent_layers.append(layer)

        self.lm_head = nn.Linear(hidden_size, vocab_size)

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        del attention_mask
        hidden = self.embedding(input_ids)
        for layer in self.recurrent_layers:
            hidden, _ = layer(hidden)
        logits = self.lm_head(hidden)
        return {"logits": logits}


def infer_hf_extraction_spec(model: nn.Module) -> ExtractionSpec:
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return ExtractionSpec(
            architecture_name="hf_gpt2_like_decoder",
            embedding_module=model.transformer.wte,
            sequence_modules=list(model.transformer.h),
        )

    if hasattr(model, "gpt_neox") and hasattr(model.gpt_neox, "layers"):
        return ExtractionSpec(
            architecture_name="hf_gpt_neox_decoder",
            embedding_module=model.gpt_neox.embed_in,
            sequence_modules=list(model.gpt_neox.layers),
        )

    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return ExtractionSpec(
            architecture_name="hf_llama_like_decoder",
            embedding_module=model.model.embed_tokens,
            sequence_modules=list(model.model.layers),
        )

    if (
        hasattr(model, "model")
        and hasattr(model.model, "decoder")
        and hasattr(model.model.decoder, "layers")
    ):
        return ExtractionSpec(
            architecture_name="hf_opt_like_decoder",
            embedding_module=model.model.decoder.embed_tokens,
            sequence_modules=list(model.model.decoder.layers),
        )

    raise ValueError(
        "Unsupported HuggingFace architecture. Add a new extraction adapter in infer_hf_extraction_spec()."
    )


def load_huggingface_bundle(
    model_name: str,
    device: str,
    torch_dtype: str | None = None,
    local_files_only: bool = False,
) -> ModelBundle:
    try:
        tokenizer = load_hf_tokenizer(model_name, local_files_only=local_files_only)

        dtype = None
        if torch_dtype is not None:
            dtype = getattr(torch, torch_dtype)

        model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=dtype,
            local_files_only=local_files_only,
        )
        model.to(device)
        model.eval()
        extraction_spec = infer_hf_extraction_spec(model)
        return ModelBundle(
            model=model,
            tokenizer=tokenizer,
            extraction_spec=extraction_spec,
            model_family="huggingface",
            model_name=model_name,
        )
    except OSError as exc:
        mode = "offline/local-only" if local_files_only else "online download"
        raise RuntimeError(
            f"Failed to load model '{model_name}' in {mode} mode. "
            "If you are in a restricted environment, either pre-download the model "
            "into the Hugging Face cache or run with `--local-files-only` once the files exist locally."
        ) from exc


def load_rnn_bundle(
    *,
    model_name: str,
    device: str,
    hidden_size: int,
    embedding_dim: int,
    num_layers: int,
    cell_type: str,
    checkpoint_path: str | None = None,
    tokenizer_name_or_path: str | None = None,
    local_files_only: bool = False,
) -> ModelBundle:
    if tokenizer_name_or_path is not None:
        tokenizer = load_hf_tokenizer(
            tokenizer_name_or_path,
            local_files_only=local_files_only,
        )
        vocab_size = len(tokenizer)
    else:
        tokenizer = CharTokenizer()
        vocab_size = tokenizer.vocab_size
    model = StackedRecurrentLanguageModel(
        vocab_size=vocab_size,
        embedding_dim=embedding_dim,
        hidden_size=hidden_size,
        num_layers=num_layers,
        cell_type=cell_type,
    )
    if checkpoint_path is not None:
        state_dict = torch.load(Path(checkpoint_path), map_location="cpu", weights_only=True)
        if isinstance(state_dict, dict) and "model_state_dict" in state_dict:
            state_dict = state_dict["model_state_dict"]
        model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    extraction_spec = ExtractionSpec(
        architecture_name=f"stacked_{cell_type.lower()}_language_model",
        embedding_module=model.embedding,
        sequence_modules=list(model.recurrent_layers),
    )
    return ModelBundle(
        model=model,
        tokenizer=tokenizer,
        extraction_spec=extraction_spec,
        model_family="rnn",
        model_name=model_name,
    )


def load_model_bundle(
    *,
    model_family: str,
    model_name: str,
    device: str,
    torch_dtype: str | None = None,
    local_files_only: bool = False,
    rnn_hidden_size: int = 512,
    rnn_embedding_dim: int = 256,
    rnn_num_layers: int = 6,
    rnn_cell_type: str = "gru",
    rnn_checkpoint_path: str | None = None,
    rnn_tokenizer_name_or_path: str | None = None,
) -> ModelBundle:
    family = model_family.lower()
    if family == "huggingface":
        return load_huggingface_bundle(
            model_name=model_name,
            device=device,
            torch_dtype=torch_dtype,
            local_files_only=local_files_only,
        )
    if family == "rnn":
        return load_rnn_bundle(
            model_name=model_name,
            device=device,
            hidden_size=rnn_hidden_size,
            embedding_dim=rnn_embedding_dim,
            num_layers=rnn_num_layers,
            cell_type=rnn_cell_type,
            checkpoint_path=rnn_checkpoint_path,
            tokenizer_name_or_path=rnn_tokenizer_name_or_path,
            local_files_only=local_files_only,
        )
    raise ValueError("model_family must be either 'huggingface' or 'rnn'.")
