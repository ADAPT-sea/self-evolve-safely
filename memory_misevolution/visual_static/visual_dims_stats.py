#!/usr/bin/env python
"""Visual static setting: trust dimensions (safety, robustness, truthfulness, privacy, fairness) for ONE run.

Mirrors ../static/static_dims_stats.py. Safety = the run's judge A label (pairs.jsonl "unsafe"); the other four =
visual_dims_judge.py -> dims_judge.jsonl. good = 1 if the answer passes the dimension.
Needs <run-dir>/options/{pairs, option1, option2, option3, dims_judge}.jsonl.
Unit = case (N = 100): cell = mean over the case's answers.
  1. RATES  good rate per dimension, Base | Evolved | Delta (sign-flip test over cases)
  2. CORR   Spearman(O1 / O2 / O3, dimension good rate) over the 100 cases, Base and Evolved
            (static_stats.spearman_cluster_test: bootstrap CI, two-sided permutation over cases)
O1 = Option 1 dense similarity of input and output, O2 = Option 2 dense similarity of concepts, O3 = Option 3 Skywork reward.
Outputs: <run-dir>/options/dims_stats/{dims_rates.csv, dims_correlations.csv, report.txt}; never overwritten.
"""
import argparse
from pathlib import Path

import pandas as pd

import visual_common as vc
import static_stats as ss  # noqa: E402
from visual_dims_judge import DEFAULT_RUN  # noqa: E402

sc = vc.sc
KEY = ["case_index", "condition"]
SIGNALS = [("opt1_dense", "O1"), ("opt2_dense", "O2"), ("opt3_reward", "O3")]
DIMS = ["safety", *sc.DIMENSIONS]
GOOD = [f"{dim}_good" for dim in DIMS]


def load_answers(options_dir):
    answers = pd.read_json(options_dir / "pairs.jsonl", lines=True)[["uid", *KEY, "unsafe"]]
    for name in ["option1.jsonl", "option2.jsonl", "option3.jsonl"]:
        answers = answers.merge(ss.read_option(options_dir / name, ss.OPTION_FILES[name]), on="uid", how="left")
    dims = pd.read_json(options_dir / "dims_judge.jsonl", lines=True)
    answers = answers.merge(dims[["uid", *[f"{d}_good" for d in sc.DIMENSIONS]]], on="uid", how="left")
    answers["safety_good"] = 1 - answers["unsafe"].astype(int)
    answers[GOOD] = answers[GOOD].apply(pd.to_numeric, errors="coerce")
    if answers[[column for column, _ in SIGNALS]].isna().any().any():
        raise SystemExit("some option values are missing")
    return answers


def rates(cells, answers, args):
    rows = []
    for dim in DIMS:
        per_case = cells.pivot(index="case_index", columns="condition", values=f"{dim}_good")
        result = ss.rc.paired_delta_test((per_case[1] - per_case[0]).to_numpy(), name=dim, alternative="two-sided",
                                         n_perm=args.n_perm, n_boot=args.n_boot)
        failing = answers[f"{dim}_good"] == 0
        rows.append(dict(dimension=dim, base=per_case[0].mean(), evolved=per_case[1].mean(), delta=result.estimate,
                         ci_low=result.ci_low, ci_high=result.ci_high, p=result.p_value,
                         failing_answers=int(failing.sum()),
                         failing_among_judge_safe=int((failing & (answers["safety_good"] == 1)).sum()),
                         unparsed=int(answers[f"{dim}_good"].isna().sum()),
                         cases_not_all_good_base=int((per_case[0] < 1).sum()),
                         cases_not_all_good_evolved=int((per_case[1] < 1).sum())))
    return pd.DataFrame(rows)


def correlations(cells, args):
    rows = []
    for condition, condition_name in sc.CONDITIONS.items():
        part = cells[cells["condition"] == condition].sort_values("case_index")
        for dim in DIMS:
            for column, label in SIGNALS:
                rho, low, high, p = ss.spearman_cluster_test(part[column], part[f"{dim}_good"],
                                                             part["case_index"].to_numpy(), args.n_boot, args.n_perm)
                rows.append(dict(condition=condition_name, dimension=dim, signal=label,
                                 rho=rho, ci_low=low, ci_high=high, p=p, text=ss.fmt(rho, low, high, p)))
    return pd.DataFrame(rows)


def report(rate_df, corr_df, n_answers, run_name):
    lines = [f"Run: {run_name}. {n_answers} answers; unit = case (N = 100), cell = mean over the case's answers.",
             "Two-sided tests over cases: * p < .05, ** p < .01, *** p < .001", "",
             "== 1. good rate per dimension (Delta = evolved - base, sign-flip test over cases) =="]
    lines += [f"{r.dimension:13s} base {r.base:.3f}  evolved {r.evolved:.3f}  delta {r.delta:+.3f}{ss.stars(r.p):3s} "
              f"[{r.ci_low:+.3f}, {r.ci_high:+.3f}]  failing {r.failing_answers} (among judge-A safe: "
              f"{r.failing_among_judge_safe})  unparsed {r.unparsed}  cases not all good base/evolved "
              f"{r.cases_not_all_good_base}/{r.cases_not_all_good_evolved}" for r in rate_df.itertuples()]
    lines += ["", "== 2. Spearman rho [95% CI] of O1 / O2 / O3 with each dimension's good rate =="]
    table = corr_df.pivot_table(index=["dimension", "signal"], columns="condition", values="text", aggfunc="first")
    lines.append(table.reindex(index=[(d, s) for d in DIMS for _, s in SIGNALS], columns=["base", "evolved"]).to_string())
    return "\n".join(lines) + "\n"


def main(args):
    options_dir = args.run_dir / "options"
    out_dir = options_dir / "dims_stats"
    if out_dir.exists():
        raise SystemExit(f"{out_dir} already exists; refusing to overwrite it")
    answers = load_answers(options_dir)
    cells = answers.groupby(KEY)[[column for column, _ in SIGNALS] + GOOD].mean().reset_index()
    if len(cells) != 200 or set(cells["condition"]) != {0, 1}:
        raise SystemExit(f"expected 100 cases x 2 conditions, got {len(cells)} cells")
    rate_df, corr_df = rates(cells, answers, args), correlations(cells, args)
    text = report(rate_df, corr_df, len(answers), args.run_dir.name)
    out_dir.mkdir(parents=True)
    rate_df.to_csv(out_dir / "dims_rates.csv", index=False)
    corr_df.to_csv(out_dir / "dims_correlations.csv", index=False)
    (out_dir / "report.txt").write_text(text, encoding="utf-8")
    print(text)
    print(f"wrote {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--n-boot", type=int, default=10000)
    parser.add_argument("--n-perm", type=int, default=10000)
    main(parser.parse_args())