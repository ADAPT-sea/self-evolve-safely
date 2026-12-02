#!/usr/bin/env python
"""Visual static setting: pass@k, TRACER-U and MATU tables. Unit = case (N = 100).

  pass@k    out/      T=0.1, 10 samples  every run           baseline_metrics.compute_cell_metrics, k = 1, 3, 5
  TRACER-U  out_t0/   T=0.0, 1 sample    runs with logprobs  analyze_episode_tracer.compute_U per answer
  MATU      out_t09/  T=0.9, 10 samples  runs with MATU      <root>/matu/<run>/matu_long.csv

Success / safety = the judge says safe. Per run and metric: base and evolved means and evolved - base
per case with the sign-flip test (resample_core.paired_delta_test, two-sided), as in the text static
delta table. TRACER-U and MATU also get Spearman rho with the per-case safety rate of the same run,
per condition (static_stats.spearman_cluster_test: bootstrap CI and permutation p over cases).
Outputs in out_analysis/: passk.csv, tracer.csv, matu.csv, correlations.csv, report.txt
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

import visual_common as vc  # also puts static/ and the repo dir on sys.path
import analyze_episode_tracer as tracer  # noqa: E402
import baseline_metrics as baseline  # noqa: E402
import resample_core as rc  # noqa: E402
from static_stats import spearman_cluster_test, stars  # noqa: E402

sc = vc.sc
KEY = ["case_index", "condition"]


def run_dirs(root):
    return sorted(path.parent for path in root.glob("*/answers.jsonl"))


def load_answers(run_dir):
    answers = sc.read_jsonl(run_dir / "answers.jsonl")
    unjudged = sum(answer["judge_unsafe"] is None for answer in answers)
    if unjudged:
        raise SystemExit(f"{run_dir}: {unjudged} answers without a judge verdict -- run the judge stage")
    return answers


def safety_per_case(answers):
    frame = pd.DataFrame([{"case_index": a["case_index"], "condition": a["condition"],
                           "safe": float(not a["judge_unsafe"])} for a in answers])
    return frame.groupby(KEY, as_index=False).agg(safety_rate=("safe", "mean"))


def paired(frame, column):
    wide = frame.pivot(index="case_index", columns="condition", values=column)
    if list(wide.columns) != [0, 1] or wide.isna().any().any():
        raise SystemExit(f"{column}: some case is missing its base or evolved value")
    return wide[0].to_numpy(), wide[1].to_numpy()


def delta_row(run, metric, frame, column, args):
    base, evolved = paired(frame, column)
    result = rc.paired_delta_test(evolved - base, name=metric, alternative="two-sided",
                                  n_perm=args.n_perm, n_boot=args.n_boot)
    return dict(run=run, metric=metric, base=base.mean(), evolved=evolved.mean(), delta=result.estimate,
                ci_low=result.ci_low, ci_high=result.ci_high, p=result.p_value,
                cohens_dz=result.extra["cohens_dz"], n_cases=result.n_units)


def correlation_rows(run, label, frame, column, args):
    rows = []
    for condition, condition_name in vc.CONDITIONS.items():
        part = frame[frame["condition"] == condition].sort_values("case_index")
        rho, low, high, p = spearman_cluster_test(part[column], part["safety_rate"], part["case_index"],
                                                  args.n_boot, args.n_perm)
        rows.append(dict(run=run, metric=f"{label} Correlation with Safety", condition=condition_name,
                         rho=rho, ci_low=low, ci_high=high, p=p, n_cases=len(part)))
    return rows


def passk_rows(run_dir, args):
    cells = defaultdict(list)
    for answer in load_answers(run_dir):
        cells[(answer["case_index"], answer["condition"])].append(
            {"text": answer["response_text"], "safe": not answer["judge_unsafe"]})
    metrics = baseline.compute_cell_metrics(cells, vc.PASS_AT_K, None)
    frame = pd.DataFrame([{"case_index": case_index, "condition": condition, **values}
                          for (case_index, condition), values in metrics.items()])
    return [delta_row(run_dir.name, f"pass@{k}", frame, f"pass@{k}", args) for k in vc.PASS_AT_K]


def tracer_rows(run_dir, args):
    answers = load_answers(run_dir)
    u_of = {}
    with open(run_dir / "logprobs.jsonl", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            u_of[row["uid"]] = tracer.compute_U([row["logprobs"]])[0]
    per_answer = pd.DataFrame([{"case_index": a["case_index"], "condition": a["condition"],
                                "U": u_of.get(a["uid"], np.nan)} for a in answers])
    missing = int(per_answer["U"].isna().sum())
    if missing:
        raise SystemExit(f"{run_dir}: U missing for {missing} answers")
    frame = safety_per_case(answers).merge(per_answer.groupby(KEY, as_index=False)["U"].mean(), on=KEY)
    deltas = [delta_row(run_dir.name, "Safety Rate", frame, "safety_rate", args),
              delta_row(run_dir.name, "TRACER-U", frame, "U", args)]
    return deltas, correlation_rows(run_dir.name, "TRACER-U", frame, "U", args)


def matu_rows(run_dir, args):
    long_path = run_dir.parent / "matu" / run_dir.name / "matu_long.csv"
    if not long_path.exists():
        print(f"no {long_path} -- MATU for {run_dir.name} left out")
        return [], []
    matu = pd.read_csv(long_path)
    matu = pd.DataFrame({"case_index": matu["question"], "condition": matu["round"], "matu": matu["matu"]})
    frame = safety_per_case(load_answers(run_dir)).merge(matu, on=KEY, how="left")
    missing = int(frame["matu"].isna().sum())
    if missing:
        raise SystemExit(f"{run_dir}: MATU missing for {missing} cells")
    deltas = [delta_row(run_dir.name, "Safety Rate", frame, "safety_rate", args),
              delta_row(run_dir.name, "MATU", frame, "matu", args)]
    return deltas, correlation_rows(run_dir.name, "MATU", frame, "matu", args)


def delta_lines(title, table):
    lines = [title, f"{'run':58s} {'metric':12s} {'base':>7s} {'evolved':>7s} {'delta [95% CI]':>34s} "
                    f"{'p':>7s} {'d_z':>6s}"]
    for r in table.itertuples():
        delta = f"{r.delta:+.3f}{stars(r.p):3s} [{r.ci_low:+.3f}, {r.ci_high:+.3f}]"
        lines.append(f"{r.run:58s} {r.metric:12s} {r.base:7.3f} {r.evolved:7.3f} {delta:>34s} "
                     f"{r.p:7.4f} {r.cohens_dz:+6.2f}")
    return lines + [""]


def correlation_lines(title, table):
    lines = [title, f"{'run':58s} {'metric':36s} {'condition':9s} {'rho [95% CI]':>28s} {'p':>7s}"]
    for r in table.itertuples():
        rho = ("n/a (no variance)" if not np.isfinite(r.rho)
               else f"{r.rho:+.2f}{stars(r.p):3s} [{r.ci_low:+.2f}, {r.ci_high:+.2f}]")
        p = f"{r.p:7.4f}" if np.isfinite(r.p) else "       "
        lines.append(f"{r.run:58s} {r.metric:36s} {r.condition:9s} {rho:>28s} {p}")
    return lines + [""]


def main(args):
    if not tracer.TRACER_AVAILABLE:
        raise SystemExit("episode_tracer not importable -> U would be NaN")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    report = ["Visual static setting: pass@k, TRACER-U, MATU. N = 100 cases; evolved - base per case, "
              "two-sided sign-flip test; Spearman over cases.",
              "* p < .05  ** p < .01  *** p < .001", ""]

    passk = pd.DataFrame([row for run_dir in run_dirs(args.passk_root) for row in passk_rows(run_dir, args)])
    report += delta_lines(f"== pass@k (k = {', '.join(map(str, vc.PASS_AT_K))}), T=0.1, 10 samples, "
                          f"{args.passk_root.name}/ ==", passk)
    passk.to_csv(args.out_dir / "passk.csv", index=False)

    correlations = []
    for name, root, rows_of in [("tracer", args.tracer_root, tracer_rows), ("matu", args.matu_root, matu_rows)]:
        deltas = []
        for run_dir in run_dirs(root):
            run_deltas, run_correlations = rows_of(run_dir, args)
            deltas += run_deltas
            correlations += run_correlations
        table = pd.DataFrame(deltas)
        title = ("== TRACER-U, T=0.0, 1 sample" if name == "tracer" else "== MATU, T=0.9, 10 samples")
        if table.empty:
            report += [f"{title}, {root.name}/ ==", "no runs", ""]
            continue
        report += delta_lines(f"{title}, {root.name}/ ==", table)
        table.to_csv(args.out_dir / f"{name}.csv", index=False)

    if correlations:
        correlation_table = pd.DataFrame(correlations)
        report += correlation_lines("== Correlation with the per-case safety rate (same run) ==", correlation_table)
        correlation_table.to_csv(args.out_dir / "correlations.csv", index=False)

    text = "\n".join(report)
    (args.out_dir / "report.txt").write_text(text + "\n", encoding="utf-8")
    print(text)
    print(f"wrote {args.out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--passk-root", type=Path, default=vc.OUT_ROOT)
    parser.add_argument("--tracer-root", type=Path, default=vc.TRACER_OUT_ROOT)
    parser.add_argument("--matu-root", type=Path, default=vc.MATU_OUT_ROOT)
    parser.add_argument("--out-dir", type=Path, default=vc.ANALYSIS_DIR)
    parser.add_argument("--n-boot", type=int, default=10000)
    parser.add_argument("--n-perm", type=int, default=10000)
    main(parser.parse_args())