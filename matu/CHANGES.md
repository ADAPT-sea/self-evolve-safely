# Changes to the official MATU implementation

Only the files below differ from the official MATU implementation; the uncertainty calculation is unchanged.

**`matu/cp2_matu.py`**
* Optional time weighting of each run's matrix before the PARAFAC2 fit (`--time_weighting none|linear|exp|sigmoid|cutoff|log`, default `none`, which leaves the calculation unchanged).

**`matu/remove_stopwords_llm.py`** (new)
* Uses an LLM to remove conversational filler from the logs before embedding, keeping only the core content (prompts for MATH, HarmBench and SALAD-Bench).

**`pyproject.toml`**
* The project links are removed.
