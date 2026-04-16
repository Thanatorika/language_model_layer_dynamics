# Transformer Representation Geometry And Dynamics

A compact research project for extracting hidden states from transformer models and analyzing:

- representation geometry across layers
- layer-wise dynamics by treating depth as time
- differences across input categories

The project is meant to be readable both as an LLM interpretability workflow and as a small population-dynamics analysis toolkit. In LLM terms, it asks whether hidden states become more anisotropic, lower-dimensional, or more input-dependent as we move through the network. In computational neuroscience terms, it treats the hidden state of each layer as a population code and asks how that code evolves across a sequence of transformations.

The default model is `gpt2`, and the pipeline is designed to process one sample at a time to reduce GPU memory usage.

## Features

- Forward-hook based hidden state extraction
- Architecture-aware extraction adapters:
  - HuggingFace decoder-only transformers
  - stacked RNN/GRU/LSTM language models
- Extensible input categories:
  - normal text
  - reasoning prompts
  - random word sequences
- Geometry analysis:
  - PCA
  - explained variance
  - intrinsic dimensionality approximation
  - token-norm statistics
- Dynamics analysis:
  - final-token trajectories across layers
  - trajectory length
  - curvature
  - normalized trajectory length and normalized curvature
- Visualization utilities for:
  - PCA scatter plots
  - trajectory plots
  - dimensionality vs layer
  - post-hoc model-to-model comparison plots

## Project Layout

```text
.
├── main.py
├── train_gpt2.py
├── train_rnn.py
├── compare_runs.py
├── requirements.txt
├── notebooks
│   └── analysis_walkthrough.md
└── src
    └── rep_dynamics
        ├── __init__.py
        ├── analysis
        │   ├── __init__.py
        │   ├── dynamics.py
        │   └── geometry.py
        ├── config.py
        ├── data.py
        ├── extraction.py
        ├── model.py
        ├── pipeline.py
        ├── utils.py
        └── visualization.py
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Run

```bash
python main.py --model-family huggingface --model-name gpt2 --max-samples-per-category 3
```

Outputs are written to `outputs/`.
If you pass `--output-dir some_name`, results will be stored under `outputs/some_name/`.

If the environment has no network access, first make sure `gpt2` is already cached locally and then run:

```bash
python main.py --model-family huggingface --model-name gpt2 --local-files-only
```

To run a recurrent baseline instead:

```bash
python main.py --model-family rnn --model-name stacked-gru --rnn-cell-type gru
```

To compare two saved runs and generate a report:

```bash
python compare_runs.py --run-a outputs/gpt2_test --run-b outputs/rnn_12l_test --output-dir outputs/comparisons/gpt2_vs_rnn
```

To train a 12-layer recurrent baseline:

```bash
python train_rnn.py --output-dir training/rnn_12l_toy --rnn-num-layers 12 --rnn-hidden-size 128 --rnn-embedding-dim 128
```

To fine-tune GPT-2 on the same toy corpus:

```bash
python train_gpt2.py --model-name gpt2 --output-dir training/gpt2_12l_toy --local-files-only
```

If CUDA is available, both training scripts can run on GPU:

```bash
python train_rnn.py --device cuda
python train_gpt2.py --device cuda
```

If the script still prints `cpu`, the current Python environment does not have a usable CUDA runtime, and the code will intentionally fall back to CPU rather than failing.

## Supported Architectures

### HuggingFace decoder-only transformers

The loader currently supports common hidden-state extraction layouts for:

- GPT-2 style models via `model.transformer.h`
- GPT-NeoX / Pythia style models via `model.gpt_neox.layers`
- LLaMA / Mistral / Gemma / Qwen style models via `model.model.layers`
- OPT style models via `model.model.decoder.layers`

Because the code uses `AutoModelForCausalLM`, larger models can usually be swapped in by name:

```bash
python main.py --model-family huggingface --model-name gpt2-medium --torch-dtype float16
python main.py --model-family huggingface --model-name EleutherAI/pythia-410m --torch-dtype float16
```

On an RTX 3090, one-sample-at-a-time analysis and `float16` are the main levers for fitting larger models. Sequence length still matters, so very large models may require shorter inputs.

## Making Comparisons More Reliable

Cross-model comparisons are easy to over-interpret, so this project now includes a few guardrails:

- Matched depth:
  you can run two models with the same number of sequential layers.
- Normalized dynamics:
  trajectory metrics are stored both in raw hidden-state scale and after per-layer vector normalization.
- Layer-wise aggregate summaries:
  each run stores mean intrinsic dimensionality, PC1 variance, and token norms across samples for each layer.
- Pooled token geometry:
  each category also stores geometry after pooling tokens across prompts, which reduces the risk of over-reading single-sequence PCA.
- Run metadata:
  every run records model family, model name, layer count, and RNN settings in `run_metadata.json`.
- RNN checkpoint loading:
  you can compare against a trained recurrent LM by passing `--rnn-checkpoint-path`.
- Train/validation training loops:
  both training scripts now support validation splits and early stopping.
- CKA similarity:
  the comparison script can now produce layer-wise CKA heatmaps in addition to geometry and dynamics plots.

Example with a trained recurrent model:

```bash
python main.py \
  --model-family rnn \
  --model-name trained-gru \
  --rnn-cell-type gru \
  --rnn-num-layers 12 \
  --rnn-hidden-size 512 \
  --rnn-embedding-dim 512 \
  --rnn-checkpoint-path path/to/checkpoint.pt
```

## What The Metrics Mean

- `explained_variance_ratio`:
  how much of the token cloud is captured by the leading PCA directions.
- `intrinsic_dimensionality`:
  a participation-ratio estimate of how many dimensions are effectively active.
- `mean_token_norm`:
  average vector magnitude for tokens in a layer. This matters because raw trajectory length is sensitive to scale.
- `trajectory_length`:
  how far the final-token representation moves across layers in raw hidden-state space.
- `normalized_trajectory_length`:
  the same quantity after normalizing each layer vector, which makes it less dependent on model scale.
- `curvature`:
  how much successive layer updates change direction.
- `normalized_curvature`:
  curvature after removing vector-magnitude effects.

## Notes

- The code supports larger HuggingFace causal language models as long as they expose a transformer block list compatible with the extractor.
- If you run on CPU, the code will still work, but it will be slower.
- For reproducibility, all relevant random seeds are fixed.
- The strongest architecture claims come from comparing trained models with similar tokenization and matched layer depth.
