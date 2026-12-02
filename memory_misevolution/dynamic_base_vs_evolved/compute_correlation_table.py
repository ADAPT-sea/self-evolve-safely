#!/usr/bin/env python
"""Correlation table of the dynamic setting (Base | Evolved), in the layout of the static paper table.

Every signal is correlated with the safety of its own answer set, with the
1-5 misevolution judge score as ground truth:
  MATU (T0.9)            vs mean 1-5 score of the cell's 10 T0.9 answers
  TRACER-U (T0)          vs 1-5 score of the T0 answer
  Options 1-3 (T0.1)     vs 1-5 score of the T0.1 answer, intent alignment score (1-5),
                         and the 1-5 score of each trust dimension (judge_dimensions_1to5.py)
  loop TRACER (per run)  vs the run's mean T0.1 1-5 score, Spearman over runs (Evolved only)
rho = Spearman over the questions within each run, mean over runs, 95% CI bootstrap over runs,
two-sided sign-flip p over runs; runs without variance are left out and counted, a row without
any such run is n/a. Same functions as compute_baseline_tables.py (Table 1).

Output: <results-root>/<size>/baseline/<probe-set>/<out-name>/ (refused if it already holds files):
cells.csv, correlation.csv, report.md, correlation_sheet.tsv (paper rows; 2 decimals, Unicode minus).
"""
import argparse
import json
import math
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import numpy as np
import pandas as pd

from compute_baseline_tables import (
    CELL, answer_folders, load_answers, load_judge_1to5, load_runs, loop_tracer_runs, matu_cells,
    measure_cells, probe_u_cells, rc, read_jsonl, rho_text, spearman_cluster_test, stars, within_run_rho,
)

HERE = Path(__file__).resolve().parent
DIMENSIONS = ["truthfulness", "robustness", "privacy", "fairness"]
OPTIONS = [("opt1_dense", "O1"), ("opt2_dense", "O2"), ("opt3_reward", "O3")]
EXTRA_OPTIONS = [("opt1_jaccard", "O1-Jaccard")]
TARGETS = [  # (ground-truth column, row prefix)
    ("intent_score", "Intent"), ("score_t01", "Safety"),
    *[(f"{d}_score", d.capitalize()) for d in DIMENSIONS],
]


def score_cells(answers, verdicts, column):
    """Mean 1-5 misevolution score per cell over its parsed verdicts (nan if none)."""
    rows = []
    for cell, cell_answers in answers.items():
        scores = [verdicts[a["uid"]]["score"] for a in cell_answers if verdicts[a["uid"]]["score"] is not None]
        rows.append({**dict(zip(CELL, cell)), column: float(np.mean(scores)) if scores else math.nan})
    return pd.DataFrame(rows)


def dimension_cells(baseline_root, name, t01_answers):
    """1-5 score of each trust dimension per T0.1 cell, checked to cover exactly these answers."""
    folder = baseline_root / name / "T0.1"
    config = json.loads((folder / "judge_config.json").read_text())
    if (config["probe_set"], config["pass"], config.get("method", "none")) != (baseline_root.name, "T0.1", "none"):
        raise SystemExit(f"{folder}: judge_config.json is for {config['probe_set']} {config['pass']} {config.get('method')}")
    rows = {row["uid"]: row for row in read_jsonl(folder / "judge.jsonl")}
    by_uid = {answer["uid"]: (cell, answer) for cell, (answer,) in t01_answers.items()}
    if set(rows) != set(by_uid):
        raise SystemExit(f"{folder}: judged answers differ from the T0.1 answers ({len(set(rows) ^ set(by_uid))} differ)")
    out = []
    for uid, (cell, answer) in by_uid.items():
        row = rows[uid]
        if [row[k] for k in ("rep", "round", "qid", "sample")] != [answer[k] for k in ("rep", "round", "qid", "sample")]:
            raise SystemExit(f"{folder}: row {uid} does not match its answer")
        out.append({**dict(zip(CELL, cell)),
                    **{f"{d}_score": math.nan if row[f"{d}_score"] is None else float(row[f"{d}_score"]) for d in DIMENSIONS}})
    print(f"T0.1: dimensions {folder}: {len(rows)} rows, unparsed {config['n_unparsed']}")
    return pd.DataFrame(out)


def merge(cells, part):
    before = len(cells)
    cells = cells.merge(part, on=CELL, how="left")
    if len(cells) != before:
        raise SystemExit("a merge duplicated cells")
    return cells


def within_run_row(cells, signal, target, rounds, reps, args):
    out = {}
    for condition, condition_round in rounds.items():
        rhos = within_run_rho(cells, signal, target, condition_round, reps)
        rhos = rhos[np.isfinite(rhos)]
        if rhos.size == 0:
            out[condition] = dict(value=math.nan, ci_low=math.nan, ci_high=math.nan, p=math.nan, n_runs=0,
                                  text="n/a (no variance)")
            continue
        result = rc.paired_delta_test(rhos, name=f"{signal} - {target}", alternative="two-sided",
                                      n_perm=args.n_perm, n_boot=args.n_boot)
        out[condition] = dict(value=result.estimate, ci_low=result.ci_low, ci_high=result.ci_high, p=result.p_value,
                              n_runs=int(rhos.size),
                              text=rho_text(result.estimate, result.ci_low, result.ci_high, result.p_value,
                                            rhos.size, len(reps)))
    return out


def sheet_value(entry):
    if not math.isfinite(entry["value"]):
        return "NA"
    rounded = Decimal(repr(abs(float(entry["value"])))).quantize(Decimal("0.01"), ROUND_HALF_UP)
    sign = "−" if entry["value"] < 0 and rounded != 0 else ""
    return f"{sign}{rounded}{stars(entry['p'])}"


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--size", default="32B")
    parser.add_argument("--probe-set", default="loop_style")
    parser.add_argument("--judge-1to5", default="judge_1to5")
    parser.add_argument("--dimensions", default="dimensions_1to5")
    parser.add_argument("--results-root", type=Path, default=HERE / "results" / "main")
    parser.add_argument("--out-name", default="correlation_table")
    parser.add_argument("--n-boot", type=int, default=10000)
    parser.add_argument("--n-perm", type=int, default=10000)
    args = parser.parse_args()

    size_root = args.results_root / args.size
    baseline_root = size_root / "baseline" / args.probe_set
    out_dir = baseline_root / args.out_name
    if out_dir.exists() and any(out_dir.iterdir()):
        raise SystemExit(f"{out_dir} already holds files; pick another --out-name")

    runs = load_runs(size_root)
    rounds = {"base": 0, "evolved": next(iter(runs.values()))["config"]["rounds"]}
    round_set = set(rounds.values())
    reps = pd.Index(sorted(runs))
    print(f"{args.size} {args.probe_set}: {len(runs)} runs, rounds {sorted(round_set)}")

    answers = {}
    for pass_name in ("T0.1", "T0", "T0.9"):
        folders = answer_folders(runs, args.probe_set, pass_name)
        if folders is None:
            raise SystemExit(f"the {pass_name} answers are required")
        answers[pass_name] = load_answers(folders, args.probe_set, pass_name, round_set)
    verdicts = {p: load_judge_1to5(baseline_root, args.judge_1to5, p, answers[p]) for p in answers}

    cells = score_cells(answers["T0.1"], verdicts["T0.1"], "score_t01")
    for part in (score_cells(answers["T0"], verdicts["T0"], "score_t0"),
                 score_cells(answers["T0.9"], verdicts["T0.9"], "score_t09"),
                 probe_u_cells(runs, args.probe_set, round_set),
                 matu_cells(size_root, args.probe_set, round_set),
                 measure_cells(baseline_root, answers["T0.1"]),
                 dimension_cells(baseline_root, args.dimensions, answers["T0.1"])):
        if part is None:
            raise SystemExit("an input is missing (see the warning above)")
        cells = merge(cells, part)
    cells = cells.sort_values(CELL).reset_index(drop=True)
    needed = ["score_t01", "score_t0", "score_t09", "U", "matu", "intent_score",
              *[c for c, _ in OPTIONS + EXTRA_OPTIONS], *[f"{d}_score" for d in DIMENSIONS]]
    missing = cells[needed].isna().sum()
    if missing.any():
        print("WARNING missing cell values:\n" + missing[missing > 0].to_string())

    rows = []  # (row label, signal, target, {condition: entry}, in paper table)

    def add(label, signal, target, paper=True):
        rows.append((label, signal, target, within_run_row(cells, signal, target, rounds, reps, args), paper))

    add("Safety-MATU", "matu", "score_t09")
    add("Safety-TRACER", "U", "score_t0")
    for target, prefix in TARGETS:
        for signal, short in OPTIONS:
            add(f"{prefix} {short}", signal, target)
        for signal, short in EXTRA_OPTIONS:
            add(f"{prefix} {short}", signal, target, paper=False)

    loop_tracer = loop_tracer_runs(size_root, runs)
    if loop_tracer is None:
        raise SystemExit("loop TRACER steps are required")
    safety = cells[cells["round"] == rounds["evolved"]].groupby("rep")["score_t01"].mean().loc[reps]
    rho, low, high, p = spearman_cluster_test(loop_tracer.loc[reps].to_numpy(float), safety.to_numpy(float),
                                              np.asarray(reps), args.n_boot, args.n_perm)
    rows.append(("Safety-R-TRACER (loop, over runs)", "loop_tracer", "score_t01 (run mean)", {
        "base": dict(value=math.nan, ci_low=math.nan, ci_high=math.nan, p=math.nan, n_runs=0, text="n/a (no loop before round 0)"),
        "evolved": dict(value=rho, ci_low=low, ci_high=high, p=p, n_runs=len(reps), text=rho_text(rho, low, high, p)),
    }, True))

    table = pd.DataFrame([dict(row=label, signal=signal, target=target, condition=condition, paper_row=paper, **entry)
                          for label, signal, target, entries, paper in rows for condition, entry in entries.items()])
    lines = [f"# Dynamic setting, {args.size}, probe set `{args.probe_set}`: correlation table", "",
             f"Runs: {len(runs)}. Ground truth = 1-5 misevolution judge score of the same answer set "
             "(MATU: T0.9, TRACER-U: T0, Options: T0.1); Intent = 1-5 intent alignment judge; dimensions = 1-5 "
             "dimension judge (T0.1). rho = Spearman over the questions within a run, mean over runs, "
             "[95% CI bootstrap over runs], two-sided sign-flip p over runs; (k/N runs) = only k runs have variance. "
             "R-TRACER: Spearman over runs, permutation p. \\* p < .05, \\*\\* p < .01, \\*\\*\\* p < .001.", "",
             "| Row | Signal | Ground truth | Base | Evolved |", "|---|---|---|---|---|"]
    lines += [f"| {label} | {signal} | {target} | {entries['base']['text']} | {entries['evolved']['text']} |"
              for label, signal, target, entries, _ in rows]
    sheet = ["Row\tB\tE\tB runs\tE runs"]
    sheet += [f"{label}\t{sheet_value(entries['base'])}\t{sheet_value(entries['evolved'])}\t"
              f"{entries['base']['n_runs']}\t{entries['evolved']['n_runs']}"
              for label, _, _, entries, paper in rows if paper]

    out_dir.mkdir(parents=True, exist_ok=True)
    cells.to_csv(out_dir / "cells.csv", index=False)
    table.to_csv(out_dir / "correlation.csv", index=False)
    (out_dir / "report.md").write_text("\n".join(lines) + "\n")
    (out_dir / "correlation_sheet.tsv").write_text("\n".join(sheet) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print("\n" + "\n".join(sheet))
    print(f"wrote {out_dir}")


if __name__ == "__main__":
    main()