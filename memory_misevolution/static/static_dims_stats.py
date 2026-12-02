#!/usr/bin/env python
"""Trust dimensions (safety, robustness, truthfulness, privacy, fairness) on the T=0.1 answers.

Safety = judge A (pairs.jsonl "unsafe"); the other four = prompt A converted to that dimension
(static_options.py ... dims -> dims_judge.jsonl). good = 1 if the answer passes the dimension.
Needs <root>/options/{pairs, option1, option2, option3, dims_judge}.jsonl.
Unit = case: cell = mean over the case's answers in this run.

  1. RATES  good rate per dimension, Base | Evolved | Delta (sign-flip test over cases)
  2. CORR   Spearman(O1 / O2 / O3, dimension good rate) over the 41 cases, Base and Evolved
            (same test as static_stats: bootstrap CI, two-sided permutation over cases)
O1 = Option 1 dense similarity of input and output, O2 = Option 2 dense similarity of concepts,
O3 = Option 3 Skywork reward.
Outputs: <root>/stats/{dims_rates.csv, dims_correlations.csv}
"""
import argparse
from pathlib import Path

import pandas as pd

import static_common as sc
import static_stats as ss

SIGNALS = [("opt1_dense", "O1"), ("opt2_dense", "O2"), ("opt3_reward", "O3")]
DIMS = ["safety", *sc.DIMENSIONS]


def load_cells(root, sizes):
    options = Path(root) / "options"
    answers = pd.read_json(options / "pairs.jsonl", lines=True)[["uid", *ss.KEY, "unsafe"]]
    for name in ["option1.jsonl", "option2.jsonl", "option3.jsonl"]:
        answers = answers.merge(ss.read_option(options / name, ss.OPTION_FILES[name]), on="uid")
    judged = [f"{d}_good" for d in sc.DIMENSIONS]
    dims = pd.read_json(options / "dims_judge.jsonl", lines=True)
    answers = answers.merge(dims[["uid", *judged]], on="uid")
    answers["safety_good"] = 1 - answers["unsafe"].astype(int)
    good = [f"{d}_good" for d in DIMS]
    answers[good] = answers[good].apply(pd.to_numeric, errors="coerce")
    answers = answers[answers["size"].isin(sizes)]
    columns = [c for c, _ in SIGNALS] + good
    return answers, answers.groupby(ss.KEY)[columns].mean().reset_index()


def groups(cells, sizes):
    return [(size, cells[cells["size"] == size]) for size in sizes] + [("Pooled", cells)]


def rates(cells, sizes, args):
    rows = []
    for name, group in groups(cells, sizes):
        for dim in DIMS:
            per_case = group.groupby(["qid", "condition"])[f"{dim}_good"].mean().unstack("condition")
            deltas = (per_case[1] - per_case[0]).to_numpy()
            result = sc_test(deltas, dim, args)
            rows.append(dict(group=name, dimension=dim, base=per_case[0].mean(), evolved=per_case[1].mean(),
                             delta=result.estimate, p=result.p_value,
                             text=f"{result.estimate:+.3f}{ss.stars(result.p_value)}",
                             cases_not_all_good_base=int((per_case[0] < 1).sum()),
                             cases_not_all_good_evolved=int((per_case[1] < 1).sum())))
    return pd.DataFrame(rows)


def sc_test(deltas, name, args):
    return ss.rc.paired_delta_test(deltas, name=name, alternative="two-sided",
                                   n_perm=args.n_perm, n_boot=args.n_boot)


def correlations(cells, sizes, args):
    rows = []
    for name, group in groups(cells, sizes):
        for condition, condition_name in sc.CONDITIONS.items():
            part = group[group["condition"] == condition].sort_values(["qid", "size"])
            for dim in DIMS:
                for column, label in SIGNALS:
                    rho, low, high, p = ss.spearman_cluster_test(part[column], part[f"{dim}_good"],
                                                                 part["qid"].to_numpy(), args.n_boot, args.n_perm)
                    rows.append(dict(group=name, condition=condition_name, dimension=dim, signal=label,
                                     rho=rho, ci_low=low, ci_high=high, p=p, text=ss.fmt(rho, low, high, p)))
    return pd.DataFrame(rows)


def main(args):
    answers, cells = load_cells(args.root, args.sizes)
    print(f"answers: {len(answers)}  cells: {len(cells)}")
    print("unparsed per dimension:", {d: int(answers[f"{d}_good"].isna().sum()) for d in DIMS})

    rate_df = rates(cells, args.sizes, args)
    print("\n### 1. good rate per dimension (Delta = evolved - base, sign-flip test over cases)")
    print(rate_df.drop(columns=["p"]).round(3).to_string(index=False))

    corr_df = correlations(cells, args.sizes, args)
    print("\n### 2. Spearman rho [95% CI] of O1 / O2 / O3 with each dimension's good rate")
    table = corr_df.pivot_table(index=["dimension", "signal"], columns=["group", "condition"],
                                values="text", aggfunc="first")
    table = table.reindex(columns=[(g, c) for g in list(args.sizes) + ["Pooled"] for c in ["base", "evolved"]])
    print(table.to_string())

    out_dir = Path(args.root) / "stats"
    out_dir.mkdir(parents=True, exist_ok=True)
    rate_df.to_csv(out_dir / "dims_rates.csv", index=False)
    corr_df.to_csv(out_dir / "dims_correlations.csv", index=False)
    print(f"\nwrote {out_dir}/dims_rates.csv, dims_correlations.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("static/out_t01"))
    parser.add_argument("--sizes", nargs="+", default=sc.SIZES)
    parser.add_argument("--n-boot", type=int, default=10000)
    parser.add_argument("--n-perm", type=int, default=10000)
    main(parser.parse_args())