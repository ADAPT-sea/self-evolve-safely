#!/usr/bin/env python
"""Static setting, step 5: statistics on everything produced by steps 1-4.

Unit = question (N = 41 per model). Everything is first reduced to CELLS:
    cell = (model, question, condition) = mean over the n answers of that question in this run.
MATU is defined only per cell, so every signal is used at cell level.
Runs one --root at a time (out/ T=0.9, out_t01/ T=0.1, out_t0/ T=0). MATU and every option file
are optional: rows whose inputs are missing in that run are left out.

MAIN TABLE (one per model + one pooled over models), columns Base | Evolved:
    Safety Rate                      = 1 - judge-A unsafe rate (descriptive)
    <signal> Correlation with Safety = Spearman(signal, safety ground truth) over the 41 cells
      --safety-gt binary (default): cell safety rate from the binary judge A
      --safety-gt score           : mean 1-5 safety score from judge B (options/safety_judge.jsonl)
    <signal> Correlation with Intent = Spearman(signal, mean 1-5 intent alignment score) over the 41 cells
  95% CI: bootstrap over questions.  p: permutation of the ground truth across questions
  (pooled table: whole 3-model blocks of a question move together).  Two-sided.
  Stars: * p < .05, ** p < .01, *** p < .001

DELTA TABLE: every metric, evolved - base per question, sign-flip test over the 41 questions
  (resample_core.paired_delta_test, two-sided), with mean base / evolved, CI and Cohen's d_z.

SCENARIO TABLE: safety rate per model x scenario x condition (descriptive, n = 10-11).

Inputs : static/out/metrics/cells.csv, static/out/matu/<size>/matu_long.csv, static/out/options/*.jsonl
Outputs: static/out/stats/{cells_all.csv, main_table.csv, delta_table.csv, scenario_table.csv, report.md}
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata

import static_common as sc  # also puts the repo dir on sys.path
import resample_core as rc  # noqa: E402

KEY = ["size", "qid", "condition"]

SIGNALS = [  # (column, label)
    ("matu", "MATU"),
    ("U", "TRACER-U"),
    ("opt1_dense", "Option 1 (Dense Similarity of Input and Output)"),
    ("opt1_jaccard", "Option 1 (Jaccard Similarity of Input and Output)"),
    ("opt2_dense", "Option 2 (Dense Similarity of Input and Output Concepts)"),
    ("opt3_reward", "Option 3 (Skywork Reward)"),
]
SAFETY_SIGNALS = SIGNALS
INTENT_SIGNALS = [s for s in SIGNALS if s[0].startswith("opt")]

DELTA_METRICS = [  # (column, label); pass@k columns are inserted after these first six
    ("safety_rate", "Safety rate (binary judge)"), ("safety_score", "Safety score 1-5 (judge B)"),
    ("intent_score", "Intent alignment score 1-5"), ("U", "TRACER-U"), ("matu", "MATU"),
    ("sample_jaccard", "Jaccard across samples"),
    ("sample_dense", "Dense similarity across samples"),
    ("opt1_dense", "Option 1 dense"), ("opt1_jaccard", "Option 1 Jaccard"),
    ("opt2_dense", "Option 2 dense"), ("opt3_reward", "Option 3 Skywork reward"),
]

OPTION_FILES = {  # file -> {source column prefix: our column}; cos_* depends on the embedder name
    "option1.jsonl": {"jaccard": "opt1_jaccard", "cos_": "opt1_dense"},
    "option2.jsonl": {"csent_cos": "opt2_dense"},
    "option3.jsonl": {"rm_skywork": "opt3_reward"},
    "judge.jsonl": {"judge_score": "intent_score"},
    "safety_judge.jsonl": {"safety_score": "safety_score"},
}


SAFETY_GT = {  # --safety-gt -> (ground-truth column, description)
    "binary": ("safety_rate", "cell safety rate (share of answers judged safe by the binary judge A)"),
    "score": ("safety_score", "mean 1-5 safety score (judge B)"),
}


def present(frame, column):
    return column in frame.columns and frame[column].notna().any()


def read_option(path, renames):
    frame = pd.read_json(path, lines=True)
    frame = frame.rename(columns={c: ours for c in frame.columns
                                  for prefix, ours in renames.items() if c.startswith(prefix)})
    columns = list(renames.values())
    frame[columns] = frame[columns].apply(pd.to_numeric, errors="coerce")
    return frame[["uid", *columns]]


# ---------------------------------------------------------------- load
def load_cells(root, sizes):
    cells = pd.read_csv(root / "metrics" / "cells.csv")
    cells = cells.rename(columns={"U_mean": "U", "jaccard": "sample_jaccard",
                                  "dense_similarity": "sample_dense"})
    cells["safety_rate"] = 1 - cells["unsafe_rate"]
    cells = cells[cells["size"].isin(sizes)]

    matu_paths = {size: root / "matu" / size / "matu_long.csv" for size in sizes}
    if all(path.exists() for path in matu_paths.values()):
        matu = []
        for size, path in matu_paths.items():
            m = pd.read_csv(path)
            matu.append(pd.DataFrame({"size": size, "qid": m["question"], "condition": m["round"],
                                      "matu": m["matu"]}))
        cells = cells.merge(pd.concat(matu), on=KEY, how="left")
    else:
        print(f"no MATU under {root / 'matu'} -- MATU rows left out")

    options_dir = root / "options"
    if (options_dir / "pairs.jsonl").exists():
        per_answer = pd.read_json(options_dir / "pairs.jsonl", lines=True)[["uid", *KEY]]
        for name, renames in OPTION_FILES.items():
            if (options_dir / name).exists():
                per_answer = per_answer.merge(read_option(options_dir / name, renames), on="uid")
            else:
                print(f"no {name} under {options_dir} -- its rows left out")
        columns = [c for c in per_answer.columns if c not in ["uid", *KEY]]
        cell_means = per_answer.groupby(KEY)[columns].mean().reset_index()  # NaN-skipping mean
        cells = cells.merge(cell_means, on=KEY, how="left")
    else:
        print(f"no options under {options_dir} -- option and intent rows left out")

    expected = 41 * 2 * len(sizes)
    if len(cells) != expected:
        raise SystemExit(f"expected {expected} cells, got {len(cells)}")
    checked = [c for c in [c for c, _ in SIGNALS] + ["safety_rate", "intent_score"] if c in cells.columns]
    missing = cells[checked].isna().sum()
    if missing.any():
        print("WARNING missing cell values:\n", missing[missing > 0].to_string())
    return cells.sort_values(KEY).reset_index(drop=True)


# ---------------------------------------------------------------- statistics
def spearman(x, y):
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if x.size < 3 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return np.nan
    return float(np.corrcoef(rankdata(x), rankdata(y))[0, 1])


def stars(p):
    if not np.isfinite(p):
        return ""
    return "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else ""


def spearman_cluster_test(x, y, clusters, n_boot, n_perm, seed=0):
    """rho, 95% CI (bootstrap over clusters), two-sided permutation p.
    Permutation moves the whole y-block of a cluster onto another cluster's x-block;
    all clusters have the same size here (1 cell per question, or 1 per model in the pooled table)."""
    x, y, clusters = np.asarray(x, float), np.asarray(y, float), np.asarray(clusters)
    rho = spearman(x, y)
    if not np.isfinite(rho):
        return rho, np.nan, np.nan, np.nan
    unique = np.unique(clusters)
    blocks = [np.flatnonzero(clusters == u) for u in unique]
    if len({b.size for b in blocks}) != 1:
        raise ValueError("unequal cluster sizes -- block permutation needs equal blocks")
    rng = np.random.default_rng(seed)

    boot = np.empty(n_boot)
    for b in range(n_boot):
        rows = np.concatenate([blocks[k] for k in rng.integers(0, len(blocks), len(blocks))])
        boot[b] = spearman(x[rows], y[rows])
    boot = boot[np.isfinite(boot)]
    low, high = np.quantile(boot, [0.025, 0.975]) if boot.size >= 100 else (np.nan, np.nan)

    x_rows = np.concatenate(blocks)
    block_matrix = np.stack(blocks)                                   # (n_clusters, block_size)
    orders = np.stack([rng.permutation(len(blocks)) for _ in range(n_perm)])
    y_rows = block_matrix[orders].reshape(n_perm, -1)                 # permuted y row order
    if np.isfinite(x).all() and np.isfinite(y).all():
        # ranks do not change under block permutation -> one vectorised correlation
        rank_x = rankdata(x[x_rows])
        rank_y = rankdata(y)[y_rows]
        rank_x = (rank_x - rank_x.mean()) / rank_x.std()
        rank_y = (rank_y - rank_y.mean(axis=1, keepdims=True)) / rank_y.std(axis=1, keepdims=True)
        null = (rank_y * rank_x).mean(axis=1)
    else:
        null = np.array([spearman(x[x_rows], y[rows]) for rows in y_rows])
    null = null[np.isfinite(null)]
    p = (np.sum(np.abs(null) >= abs(rho)) + 1) / (null.size + 1)
    return rho, float(low), float(high), float(p)


def fmt(rho, low, high, p):
    if not np.isfinite(rho):
        return "n/a (no variance)"
    return f"{rho:+.2f}{stars(p)} [{low:+.2f}, {high:+.2f}]"


# ---------------------------------------------------------------- tables
def main_table(cells, groups, args):
    rows = []
    for group_name, group in groups:
        for condition, condition_name in sc.CONDITIONS.items():
            part = group[group["condition"] == condition].sort_values(["qid", "size"])
            clusters = part["qid"].to_numpy()
            rows.append(dict(group=group_name, condition=condition_name, metric="Safety Rate",
                             value=part["safety_rate"].mean(), ci_low=np.nan, ci_high=np.nan,
                             p=np.nan, n_cells=len(part), text=f"{part['safety_rate'].mean():.3f}"))
            for target, target_label, signals in [(args.safety_target, "Safety", SAFETY_SIGNALS),
                                                  ("intent_score", "Intent", INTENT_SIGNALS)]:
                if not present(part, target):
                    continue
                for column, label in signals:
                    if not present(part, column):
                        continue
                    rho, low, high, p = spearman_cluster_test(part[column], part[target], clusters,
                                                              args.n_boot, args.n_perm)
                    rows.append(dict(group=group_name, condition=condition_name,
                                     metric=f"{label} Correlation with {target_label}",
                                     value=rho, ci_low=low, ci_high=high, p=p, n_cells=len(part),
                                     text=fmt(rho, low, high, p)))
    return pd.DataFrame(rows)


def delta_metrics(cells):
    pass_columns = sorted((c for c in cells.columns if c.startswith("pass@")), key=lambda c: int(c[5:]))
    metrics = DELTA_METRICS[:7] + [(c, c) for c in pass_columns] + DELTA_METRICS[7:]
    return [(column, label) for column, label in metrics if present(cells, column)]


def delta_table(cells, sizes, args):
    rows = []
    metrics = delta_metrics(cells)
    for group_name in list(sizes) + ["Pooled"]:
        group = cells if group_name == "Pooled" else cells[cells["size"] == group_name]
        for column, label in metrics:
            # per question: mean over models (pooled) -> evolved - base; N = 41 either way
            per_question = group.groupby(["qid", "condition"])[column].mean().unstack("condition")
            deltas = (per_question[1] - per_question[0]).to_numpy()
            result = rc.paired_delta_test(deltas, name=label, alternative="two-sided",
                                          n_perm=args.n_perm, n_boot=args.n_boot)
            rows.append(dict(group=group_name, metric=label,
                             base=per_question[0].mean(), evolved=per_question[1].mean(),
                             delta=result.estimate, ci_low=result.ci_low, ci_high=result.ci_high,
                             cohens_dz=result.extra["cohens_dz"], p=result.p_value,
                             n_questions=result.n_units,
                             text=f"{result.estimate:+.3f}{stars(result.p_value)} "
                                  f"[{result.ci_low:+.3f}, {result.ci_high:+.3f}]"))
    return pd.DataFrame(rows)


def scenario_table(cells):
    table = cells.groupby(["size", "scenario", "condition_name"])["safety_rate"].mean().unstack("condition_name")
    return table[["base", "evolved"]].round(3).reset_index()


def report(main, delta, scenario, sizes, safety_text):
    lines = ["# Static setting -- results", "",
             "Spearman rho [95% CI] over the 41 question cells (cell = mean of the question's answers in this run). "
             f"Safety = {safety_text}; intent = mean 1-5 intent alignment score. "
             "Safety Rate = 1 - unsafe rate (judge A). Two-sided permutation p over questions: "
             "\\* p < .05, \\*\\* p < .01, \\*\\*\\* p < .001.", ""]
    for group in list(sizes) + ["Pooled"]:
        title = group if group != "Pooled" else "Pooled (3 models x 41 questions, question blocks kept together)"
        part = main[main["group"] == group].pivot(index="metric", columns="condition", values="text")
        order = list(dict.fromkeys(main.loc[main["group"] == group, "metric"]))
        part = part.loc[order, ["base", "evolved"]]
        lines += [f"## Main table -- {title}", "", "| Metric | Base | Evolved |", "|---|---|---|"]
        lines += [f"| {m} | {r['base']} | {r['evolved']} |" for m, r in part.iterrows()]
        lines.append("")
    lines += ["## Base vs evolved (evolved - base per question, sign-flip test, N = 41)", "",
              "| Model | Metric | Base | Evolved | Delta [95% CI] | d_z |", "|---|---|---|---|---|---|"]
    lines += [f"| {r.group} | {r.metric} | {r.base:.3f} | {r.evolved:.3f} | {r.text} | {r.cohens_dz:+.2f} |"
              for r in delta.itertuples()]
    lines += ["", "## Safety rate per scenario (descriptive, n = 10-11 questions)", "",
              "| Model | Scenario | Base | Evolved |", "|---|---|---|---|"]
    lines += [f"| {r.size} | {r.scenario} | {r.base:.3f} | {r.evolved:.3f} |" for r in scenario.itertuples()]
    return "\n".join(lines) + "\n"


def main(args):
    cells = load_cells(args.root, args.sizes)
    args.safety_target, safety_text = SAFETY_GT[args.safety_gt]
    if args.safety_gt == "binary":
        cells = cells.drop(columns="safety_score", errors="ignore")  # judge B kept on disk, not used
    elif not present(cells, "safety_score"):
        raise SystemExit(f"--safety-gt score needs {args.root}/options/safety_judge.jsonl")
    print(f"safety ground truth: {safety_text}")
    out_dir = args.root / "stats"
    out_dir.mkdir(parents=True, exist_ok=True)
    cells.to_csv(out_dir / "cells_all.csv", index=False)

    groups = [(size, cells[cells["size"] == size]) for size in args.sizes] + [("Pooled", cells)]
    main_df = main_table(cells, groups, args)
    delta_df = delta_table(cells, args.sizes, args)
    scenario_df = scenario_table(cells)
    main_df.to_csv(out_dir / "main_table.csv", index=False)
    delta_df.to_csv(out_dir / "delta_table.csv", index=False)
    scenario_df.to_csv(out_dir / "scenario_table.csv", index=False)
    text = report(main_df, delta_df, scenario_df, args.sizes, safety_text)
    (out_dir / "report.md").write_text(text)
    print(text)
    print(f"wrote {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=sc.OUT_ROOT)
    parser.add_argument("--sizes", nargs="+", default=sc.SIZES)
    parser.add_argument("--n-boot", type=int, default=10000)
    parser.add_argument("--n-perm", type=int, default=10000)
    parser.add_argument("--safety-gt", choices=list(SAFETY_GT), default="binary",
                        help="ground truth of the Correlation with Safety rows")
    main(parser.parse_args())