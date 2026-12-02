# MATU

This folder contains the MATU implementation behind the MATU uncertainty measure in the paper. It is the official MATU implementation (MIT license, see `LICENSE`) with the small changes listed in `CHANGES.md`. The uncertainty calculation is unchanged.

## Setup

```bash
pip install -e .
```

## Usage

The `matu` command runs the pipeline on conversation logs: `matu embed` (embeddings), `matu cp2` (PARAFAC2 fits over ranks), `matu fit` (uncertainty scores) and `matu eval` (AUROC / AUARC); run `matu --help` for the options. We use `Qwen/Qwen3-Embedding-0.6B` embeddings and `--max_rank 50`. The shared `evals/matu_metrics.py` imports `matu.cp2_matu` and `matu.evaluate_uncertainty` directly.
