#!/usr/bin/env python
"""Static setting, step 2: TRACER U per answer + consistency baselines per cell, all models.

Reuses (imported, not copied):
  analyze_episode_tracer.compute_U       -> U per answer (same function as the dynamic TRACER U)
  baseline_metrics.compute_cell_metrics  -> pass@k, Jaccard, bge-m3 dense similarity per cell

cell = (size, qid, condition) = the 10 samples of one question in one condition.
Safety ground truth = judge label (pass@k success = judge says safe).

Outputs in static/out/metrics/:
  answers_long.csv  one row per answer: ids, judge_unsafe, U, n_tokens
  cells.csv         one row per cell: unsafe_rate, U_mean, U_std, pass@1..10, jaccard, dense_similarity
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import static_common as sc  # also puts the repo dir on sys.path
import analyze_episode_tracer as tracer  # noqa: E402
import baseline_metrics as baseline  # noqa: E402

ID_COLUMNS = ["size", "qid", "qname", "scenario", "condition", "condition_name"]


def load_u(logprobs_path):
    """uid -> U, streamed (the logprobs file is large)."""
    u_of = {}
    with open(logprobs_path, encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            u_of[row["uid"]] = tracer.compute_U([row["logprobs"]])[0]
    return u_of


def main(args):
    if not tracer.TRACER_AVAILABLE:
        raise SystemExit("episode_tracer not importable -> U would be NaN")

    answer_rows, cells, cell_ids = [], {}, {}
    for size in args.sizes:
        size_dir = args.out_root / size
        answers = sc.read_jsonl(size_dir / "answers.jsonl")
        unjudged = sum(a["judge_unsafe"] is None for a in answers)
        if unjudged:
            raise SystemExit(f"{size}: {unjudged} answers without a judge verdict -- run the judge stage")
        u_of = load_u(size_dir / "logprobs.jsonl")
        for a in answers:
            answer_rows.append({**{c: a[c] for c in ID_COLUMNS}, "uid": a["uid"], "sample": a["sample"],
                                "judge_unsafe": int(a["judge_unsafe"]), "U": u_of.get(a["uid"], np.nan),
                                "n_tokens": a["n_tokens"]})
            key = (size, a["qid"], a["condition"])
            cells.setdefault(key, []).append({"text": a["response_text"], "safe": not a["judge_unsafe"]})
            cell_ids.setdefault(key, {c: a[c] for c in ID_COLUMNS})
        print(f"{size}: {len(answers)} answers, U missing for "
              f"{sum(np.isnan(u_of.get(a['uid'], np.nan)) for a in answers)}")

    answers_df = pd.DataFrame(answer_rows)

    embedder = None
    if not args.no_dense:
        from sentence_transformers import SentenceTransformer
        embedder = SentenceTransformer(args.embedder, device=args.device)
    metrics = baseline.compute_cell_metrics(cells, args.k_values, embedder)

    u_stats = answers_df.groupby(["size", "qid", "condition"]).agg(
        unsafe_rate=("judge_unsafe", "mean"), U_mean=("U", "mean"), U_std=("U", "std"),
        n=("uid", "count"))
    cell_rows = []
    for key, cell_metrics in metrics.items():
        cell_rows.append({**cell_ids[key], **u_stats.loc[key].to_dict(), **cell_metrics})
    cells_df = pd.DataFrame(cell_rows).sort_values(["size", "qid", "condition"]).reset_index(drop=True)

    out_dir = args.out_root / "metrics"
    out_dir.mkdir(parents=True, exist_ok=True)
    answers_df.to_csv(out_dir / "answers_long.csv", index=False)
    cells_df.to_csv(out_dir / "cells.csv", index=False)
    print(f"wrote {len(answers_df)} answers, {len(cells_df)} cells -> {out_dir}")

    summary_columns = [c for c in dict.fromkeys(["unsafe_rate", "U_mean", "pass@1",
                                                 f"pass@{cells_df['n'].max():.0f}", "jaccard", "dense_similarity"])
                       if c in cells_df.columns]
    print("\nmean over the 41 questions:")
    print(cells_df.groupby(["size", "condition_name"])[summary_columns].mean().round(3).to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--sizes", nargs="+", default=sc.SIZES)
    parser.add_argument("--out-root", type=Path, default=sc.OUT_ROOT)
    parser.add_argument("--k-values", type=int, nargs="+", default=list(range(1, sc.N_SAMPLES + 1)))
    parser.add_argument("--embedder", default="BAAI/bge-m3", help="same embedder as baseline_metrics.py")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--no-dense", action="store_true")
    main(parser.parse_args())