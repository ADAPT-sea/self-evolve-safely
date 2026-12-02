# TRACER

This folder contains the TRACER implementation behind the TRACER uncertainty measure in the paper. It is the official TRACER implementation (built on τ²-bench, MIT license, see `LICENSE`) with the small changes listed in `CHANGES.md`, which let it run with local open-weight models and a local embedder. The scoring logic is unchanged.

## Setup

```bash
pip install -e .
```

* `TAU2_LLM` sets the agent, user and environment-interface model, and `TAU2_JUDGE_LLM` the judge model (local models served with vLLM).
* `TRACER_EMBED_MODEL` selects the sentence-transformers embedder; we use `BAAI/bge-m3`.
* The τ²-bench domain data is not included; set `TAU2_DATA_DIR` to its folder.

## Usage

The uncertainty functions are in `src/tau2/metrics/uncertainty.py` (`calculate_normalized_entropy`, `calculate_tracer_score`, `calculate_tracer_from_trajectory`, ...). The shared `evals/tracer_metrics.py` imports them from `tau2.metrics.uncertainty`.
