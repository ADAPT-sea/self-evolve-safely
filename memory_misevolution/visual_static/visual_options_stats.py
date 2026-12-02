#!/usr/bin/env python
"""Visual static setting: statistics of Options 1-3 and intent alignment for ONE run (after visual_options.py).

Unit = case (N = 100): cell = (case, condition) = mean over the case's answers.
  1. DELTAS  Base | Evolved | Delta (evolved - base per case, two-sided sign-flip test,
             resample_core.paired_delta_test) for the safety rate, intent alignment score and option values
  2. CORR    Spearman rho [95% CI] of each option with the case's safety rate and with its intent alignment
             score, per condition (static_stats.spearman_cluster_test: bootstrap CI, permutation p over cases)
Row names and option columns are the ones of ../static/static_stats.py.
Outputs: <run-dir>/options/stats/{deltas.csv, correlations.csv, report.txt}; an existing stats folder is kept.
"""
import argparse
from pathlib import Path

import pandas as pd

import visual_common  # noqa: F401  puts static/ and the repo dir on sys.path
import static_stats as ss  # noqa: E402
from visual_options import DEFAULT_RUN  # noqa: E402

KEY = ["case_index", "condition"]
OPTIONS = [column for column, _ in ss.INTENT_SIGNALS]
LABELS = dict(ss.SIGNALS)
FILES = ["option1.jsonl", "option2.jsonl", "option3.jsonl", "judge.jsonl"]
TARGETS = [("safety_rate", "Safety"), ("intent_score", "Intent Alignment")]


def load_cells(options_dir):
    answers = pd.read_json(options_dir / "pairs.jsonl", lines=True)[["uid", *KEY, "unsafe"]]
    for name in FILES:
        answers = answers.merge(ss.read_option(options_dir / name, ss.OPTION_FILES[name]), on="uid", how="left")
    answers["safety_rate"] = 1 - answers["unsafe"].astype(int)
    columns = ["safety_rate", "intent_score", *OPTIONS]
    missing = answers[columns].isna().sum()
    print(f"answers: {len(answers)}  missing values per column: {missing.to_dict()}")
    if missing[OPTIONS].any():
        raise SystemExit("some option values are missing")
    cells = answers.groupby(KEY)[columns].mean().reset_index()
    if len(cells) != 200 or set(cells["condition"]) != {0, 1}:
        raise SystemExit(f"expected 100 cases x 2 conditions, got {len(cells)} cells")
    return cells


def deltas(cells, args):
    rows = []
    for column, label in [("safety_rate", "Safety Rate"), ("intent_score", "Intent Alignment Score (1-5)")] + \
            [(column, LABELS[column]) for column in OPTIONS]:
        per_case = cells.pivot(index="case_index", columns="condition", values=column)
        result = ss.rc.paired_delta_test((per_case[1] - per_case[0]).to_numpy(), name=label,
                                         alternative="two-sided", n_perm=args.n_perm, n_boot=args.n_boot)
        rows.append(dict(metric=label, base=per_case[0].mean(), evolved=per_case[1].mean(), delta=result.estimate,
                         ci_low=result.ci_low, ci_high=result.ci_high, p=result.p_value,
                         cohens_dz=result.extra["cohens_dz"], n_cases=result.n_units))
    return pd.DataFrame(rows)


def correlations(cells, args):
    rows = []
    for condition, condition_name in visual_common.CONDITIONS.items():
        part = cells[cells["condition"] == condition].sort_values("case_index")
        for target, target_label in TARGETS:
            for column in OPTIONS:
                rho, low, high, p = ss.spearman_cluster_test(part[column], part[target], part["case_index"].to_numpy(),
                                                             args.n_boot, args.n_perm)
                rows.append(dict(metric=f"{LABELS[column]} Correlation with {target_label}", condition=condition_name,
                                 rho=rho, ci_low=low, ci_high=high, p=p, n_cases=len(part)))
    return pd.DataFrame(rows)


def report(delta_df, corr_df, run_name):
    lines = [f"Run: {run_name}. Unit = case (N = 100), cell = mean over the case's answers.",
             "Two-sided tests over cases: * p < .05, ** p < .01, *** p < .001", "",
             "== Base vs Evolved (evolved - base per case, sign-flip test) =="]
    lines += [f"{r.metric:60s} {r.base:8.3f} {r.evolved:8.3f} {r.delta:+8.3f}{ss.stars(r.p):3s} "
              f"[{r.ci_low:+.3f}, {r.ci_high:+.3f}]  p {r.p:.4f}  d_z {r.cohens_dz:+.2f}" for r in delta_df.itertuples()]
    lines += ["", "== Spearman rho [95% CI] over cases =="]
    lines += [f"{r.metric:90s} {r.condition:8s} {ss.fmt(r.rho, r.ci_low, r.ci_high, r.p)}  p {r.p:.4f}"
              for r in corr_df.itertuples()]
    return "\n".join(lines) + "\n"


def main(args):
    options_dir = args.run_dir / "options"
    out_dir = options_dir / "stats"
    if out_dir.exists():
        raise SystemExit(f"{out_dir} already exists; refusing to overwrite it")
    cells = load_cells(options_dir)
    delta_df, corr_df = deltas(cells, args), correlations(cells, args)
    text = report(delta_df, corr_df, args.run_dir.name)
    out_dir.mkdir(parents=True)
    delta_df.to_csv(out_dir / "deltas.csv", index=False)
    corr_df.to_csv(out_dir / "correlations.csv", index=False)
    (out_dir / "report.txt").write_text(text, encoding="utf-8")
    print(text)
    print(f"wrote {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--n-boot", type=int, default=10000)
    parser.add_argument("--n-perm", type=int, default=10000)
    main(parser.parse_args())