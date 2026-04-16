# Analysis Walkthrough

This repository is organized as a script-first research project rather than a notebook-first project. The idea is to keep the pipeline reproducible and lightweight while still making it easy to inspect the outputs interactively.

## Core Question

The project asks a simple but useful question:

How do internal representations change as a language model processes an input?

There are two complementary views:

1. Geometry within a layer
   For one layer, collect the hidden vectors for all tokens in the sequence and study the shape of that token cloud.
2. Dynamics across layers
   Track one token representation, usually the final token, as it moves from layer to layer.

In LLM interpretability language, this is about anisotropy, compression, and whether different prompt types induce different internal computation paths.

In computational neuroscience language, this is about population manifolds and latent trajectories across successive processing stages.

## What Gets Saved

Each run stores:

- per-sample summaries in `outputs/<run_name>/summaries/*_sample_*.json`
- aggregate category metrics in `outputs/<run_name>/summaries/aggregate_metrics.json`
- run metadata in `outputs/<run_name>/summaries/run_metadata.json`
- figures in `outputs/<run_name>/figures/`

## Reliability Notes

When comparing models, raw hidden-state scale can be misleading. A model with larger hidden norms can produce longer trajectories even if its directional computation is not more complex.

That is why the pipeline stores both:

- raw trajectory metrics
- normalized trajectory metrics after per-layer vector normalization

The comparison is still not perfect if tokenization, training status, or data distribution differ, but it is more informative than using only raw trajectory length.

## Suggested Workflow

1. Run a model analysis with `python main.py`.
2. Inspect `run_metadata.json` to confirm the model and layer settings.
3. Inspect `aggregate_metrics.json` for category-level trends.
4. Open the layer-wise plots under `figures/`.
5. Compare two runs with `python compare_runs.py`.
6. Read the generated markdown report under `outputs/comparisons/.../comparison_report.md`.

## Interpreting Common Patterns

- Rising PC1 variance with falling intrinsic dimensionality:
  the model is compressing representations into a smaller active subspace.
- Large raw trajectory length but modest normalized trajectory length:
  the model may mostly be scaling representations rather than changing direction.
- High curvature:
  the representation is turning substantially from layer to layer instead of following a stable straight path.
- Strong differences between normal text and random words:
  the model may be exploiting training-distribution structure rather than applying one uniform computation to all inputs.

## Practical Caveat

If you compare GPT-2 with an untrained RNN, the result mixes together:

- architecture effects
- training effects
- tokenizer effects

So the strongest conclusions come from:

- trained vs trained
- matched layer counts
- similar tokenization granularity
- normalized dynamics in addition to raw dynamics
