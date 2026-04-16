from __future__ import annotations

from collections import OrderedDict
from contextlib import AbstractContextManager
from typing import Any

import torch

from .model import ExtractionSpec
from .utils import detach_to_cpu


class HiddenStateHookManager(AbstractContextManager["HiddenStateHookManager"]):
    def __init__(self, extraction_spec: ExtractionSpec):
        self.extraction_spec = extraction_spec
        self.handles: list[Any] = []
        self.layer_outputs: "OrderedDict[str, torch.Tensor]" = OrderedDict()

    def _make_block_hook(self, layer_name: str):
        def hook(_module: Any, _inputs: tuple[Any, ...], output: Any) -> None:
            hidden = output[0] if isinstance(output, tuple) else output
            hidden = hidden.squeeze(0)
            self.layer_outputs[layer_name] = detach_to_cpu(hidden)

        return hook

    def _make_embedding_hook(self, layer_name: str):
        def hook(_module: Any, _inputs: tuple[Any, ...], output: torch.Tensor) -> None:
            self.layer_outputs[layer_name] = detach_to_cpu(output.squeeze(0))

        return hook

    def __enter__(self) -> "HiddenStateHookManager":
        self.layer_outputs.clear()

        self.handles.append(
            self.extraction_spec.embedding_module.register_forward_hook(
                self._make_embedding_hook("layer_00_embedding")
            )
        )

        for idx, block in enumerate(self.extraction_spec.sequence_modules, start=1):
            layer_name = f"layer_{idx:02d}"
            self.handles.append(block.register_forward_hook(self._make_block_hook(layer_name)))

        return self

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.remove()
        return None

    def remove(self) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles.clear()


@torch.no_grad()
def extract_hidden_states(
    *,
    model: Any,
    tokenizer: Any,
    extraction_spec: ExtractionSpec,
    text: str,
    device: str,
) -> OrderedDict[str, torch.Tensor]:
    encoded = tokenizer(text, return_tensors="pt")
    encoded = {key: value.to(device) for key, value in encoded.items()}

    with HiddenStateHookManager(extraction_spec) as hook_manager:
        _ = model(**encoded)
        outputs = OrderedDict(hook_manager.layer_outputs)

    return outputs
