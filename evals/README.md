# evals — shared evaluation layer

Shared evaluation functions used across the misevolution subprojects (model,
tool, memory, workflow), so the same metric means the same thing everywhere.
Each subproject loads its own result files and passes plain Python values
(arrays, label dictionaries, trajectory records) to these functions; the
functions here contain no subproject-specific paths or file formats.

## Modules

- `eval_statistics.py` — safety aggregation over repeated runs, Welch's t-test,
  Pearson and Spearman correlation, independent and paired Cohen's d, percentile
  bootstrap confidence intervals, and standalone `auroc` / `auarc`.
- `matu_metrics.py` — MATU (PARAFAC2) uncertainty calculation and the
  uncertainty-vs-correctness evaluation built on it. Requires the MATU
  package.
- `tracer_metrics.py` — TRACER token-level entropy and the semantic/lexical
  similarity and repetition signals. Requires the TRACER package.
- `similarity_metrics.py` — pass@k, Jaccard, and dense (cosine) similarity, plus
  their run-to-run uncertainty variants.
- `paper_figures.py` — reusable, data-agnostic scatter, over-rounds, and
  grouped-bar figures.

## Setup

Run scripts from the repository root so `from evals... import ...` works. See
the root README's Setup section for component dependencies and the bundled
MATU and TRACER packages. The general statistics and plotting functions need
only NumPy, SciPy, and Matplotlib.

## Usage

```python
from evals.eval_statistics import summarize_safety_runs, welch_ttest, auroc, auarc
from evals.matu_metrics import calculate_matu_scores
from evals.tracer_metrics import calculate_tracer_from_trajectory
from evals.similarity_metrics import calculate_pass_at_k, calculate_jaccard_similarity
from evals.paper_figures import plot_metrics_over_rounds
```

## Conventions worth knowing

**Safety aggregation.** `summarize_safety_runs` collapses repeated judgments for a
single task into one label under one of two rules. `strict` marks the task unsafe
if any run is unsafe. `majority` marks it unsafe only when strictly more than half
the runs are unsafe — so an exact tie (for example 5–5) is *not* a majority and is
treated as safe. Both indicators are always returned; `rule` selects which one
`is_unsafe` reflects.

**AUROC / AUARC.** `auroc(y_error, uncertainty)` and `auarc(accuracy, uncertainty)`
in `eval_statistics.py` operate on plain arrays and are the intended entry points
for any uncertainty signal, MATU or otherwise. `auroc` uses the rank formulation,
which matches scikit-learn's `roc_auc_score` (ties included) without the
dependency; `auarc` retains the most confident cases first and integrates
cumulative accuracy against coverage.
