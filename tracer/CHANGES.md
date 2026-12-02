# Changes to the official TRACER implementation

Based on the official TRACER implementation (commit dba3de2). Only the files below differ; the scoring logic is unchanged.

**`src/tau2/config.py`**
* The four hardcoded OpenAI models are replaced by environment variables, so the benchmark runs on a local vLLM server.
* `TAU2_LLM` sets the agent, user and environment-interface model; `TAU2_JUDGE_LLM` sets the judge separately, so the judge can stay fixed while the agent size varies.

**`src/tau2/metrics/uncertainty.py`**
* Vertex AI embeddings are replaced with local `sentence-transformers`, so the code runs offline.
* The embedder is selected with `TRACER_EMBED_MODEL`; we use `bge-m3`.

**`src/tau2/scripts/diagnose_and_optimize_tracer.py`**
* Adapters read the current τ²-bench `simulations` JSON format instead of the old `results` format.
* Fixed an actor-routing bug: the `user_coherence` check was in the agent-only branch, so `Do_user` was always 0.0 and its AUROC always 0.5.
* Only the file reading changed; most of the diff is whitespace.

**`src/tau2/scripts/cross_validate_tracer.py`** (new)
* The diagnostic tunes about 20k configurations and reports the best AUROC on the same data, which is optimistic. This script tunes on training folds, freezes the configuration and scores the held-out folds.
* It also reports an untuned `D_a`-only baseline, to check whether the tuned composite beats the best single signal out of sample.

**`src/tau2/environment/tool.py`**
* The source credit at the top of the file is kept without its link.
