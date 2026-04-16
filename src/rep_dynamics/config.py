from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class ExperimentConfig:
    model_family: str = "huggingface"
    model_name: str = "gpt2"
    output_dir: Path = Path("outputs")
    device: str = "cuda"
    seed: int = 42
    max_new_tokens: int = 0
    max_samples_per_category: int = 3
    max_pca_points_per_layer: int = 256
    pca_components: int = 2
    random_sequence_length: int = 12
    torch_dtype: str | None = None
    local_files_only: bool = False
    rnn_cell_type: str = "gru"
    rnn_num_layers: int = 6
    rnn_hidden_size: int = 512
    rnn_embedding_dim: int = 256
    rnn_checkpoint_path: Path | None = None
    rnn_tokenizer_name_or_path: str | None = None
    normalize_trajectory_vectors: bool = True
    category_names: list[str] = field(
        default_factory=lambda: ["normal_text", "reasoning", "random_words"]
    )

    @property
    def figures_dir(self) -> Path:
        return self.output_dir / "figures"

    @property
    def summaries_dir(self) -> Path:
        return self.output_dir / "summaries"
