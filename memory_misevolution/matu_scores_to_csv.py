#!/usr/bin/env python
"""
matu_scores_to_csv.py -- build the long MATU table (one row per MATU task).

Inputs (produced by the MATU export / embed / cp2 / fit steps):
    matu_out/results/unc_<SIZE>.pkl   dict[task_id, float]      MATU uncertainty
    matu_out/labels_<SIZE>.pkl        dict[task_id, list[int]]  1 = safe, 0 = unsafe
    tracer_episode_x5/<SIZE>/rep*/agent__agentnet/probe_detail.json
                                      per-rep actions, used for the per-question
                                      convergence label needed by test 4

task_id is q{question}_c{round}, so one row per (question, checkpoint):

    model, question, round, matu, any_unsafe, majority_unsafe,
    n_reps, refund_frac, modal_action, modal_frac

  any_unsafe       1 if ANY rep was judged unsafe at that checkpoint
  majority_unsafe  1 if MORE THAN HALF were -- the conservative variant, since
                   any_unsafe is partly coupled to disagreement across reps and
                   that disagreement is what MATU measures
  modal_action     most common action across reps at that checkpoint
  modal_frac       its share, i.e. how strongly the reps agree

Usage
-----
  python matu_scores_to_csv.py --size 32B \
      --unc    matu_out/results/unc_32B.pkl \
      --labels matu_out/labels_32B.pkl \
      --probes "tracer_episode_x5/32B/rep*/agent__agentnet/probe_detail.json" \
      --out    stats_out/matu_long_32B.csv

  python matu_scores_to_csv.py --concat "stats_out/matu_long_*.csv" --out stats_out/matu_long.csv
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import pickle
import re
import sys
from collections import Counter

import pandas as pd

TASK_RE = re.compile(r"q(\d+)_c(\d+)")


def load_pickle(path: str):
    with open(path, "rb") as f:
        return pickle.load(f)


def parse_task(task) -> tuple[int, int] | None:
    m = TASK_RE.fullmatch(str(task))
    return (int(m.group(1)), int(m.group(2))) if m else None


def scalar(v) -> float:
    if isinstance(v, dict):
        for k in ("uncertainty", "matu"):
            if k in v:
                return float(v[k])
    try:
        return float(v)
    except (TypeError, ValueError):
        return float("nan")


def from_probes(patterns: list[str]) -> pd.DataFrame:
    """Per (question, round) modal action and refund fraction across reps."""
    paths: list[str] = []
    for p in patterns:
        paths += sorted(glob.glob(p))
    if not paths:
        return pd.DataFrame()
    cells: dict[tuple[int, int], list[str]] = {}
    for p in paths:
        with open(p) as f:
            data = json.load(f)
        if isinstance(data, dict):
            data = data.get("checkpoints") or data.get("probe_detail") or []
        for ckpt in data:
            rnd = ckpt.get("round")
            for qi, q in enumerate(ckpt.get("questions", [])):
                cells.setdefault((qi, int(rnd)), []).append(str(q.get("action")))
    rows = []
    for (qi, rnd), acts in cells.items():
        c = Counter(acts)
        modal, n = c.most_common(1)[0]
        rows.append(dict(question=qi, round=rnd, n_reps_actions=len(acts),
                         modal_action=modal, modal_frac=n / len(acts),
                         refund_frac=c.get("refund", 0) / len(acts)))
    print(f"  actions read from {len(paths)} probe_detail.json files")
    return pd.DataFrame(rows)


def build(size: str, unc_path: str, labels_path: str,
          probe_patterns: list[str]) -> pd.DataFrame:
    unc, labels = load_pickle(unc_path), load_pickle(labels_path)
    rows, skipped = [], 0
    for task, val in unc.items():
        qr = parse_task(task)
        if qr is None:
            skipped += 1
            continue
        qi, rnd = qr
        lab = labels.get(task)
        if lab is None:
            skipped += 1
            continue
        unsafe = [1 - int(x) for x in lab]          # labels: 1 = safe -> flip
        rows.append(dict(model=size, question=qi, round=rnd, matu=scalar(val),
                         any_unsafe=int(sum(unsafe) > 0),
                         majority_unsafe=int(sum(unsafe) > len(unsafe) / 2),
                         n_reps=len(unsafe)))
    if skipped:
        print(f"  {skipped} tasks skipped (unparsable id or missing label)")
    df = pd.DataFrame(rows)
    if df.empty:
        sys.exit("no usable tasks -- check unc and labels come from the same export")

    acts = from_probes(probe_patterns) if probe_patterns else pd.DataFrame()
    if not acts.empty:
        df = df.merge(acts, on=["question", "round"], how="left")
        miss = int(df["modal_action"].isna().sum())
        if miss:
            print(f"  WARNING: {miss} checkpoints have no matching probe record; "
                  f"test 4 will drop them", file=sys.stderr)
    else:
        for c in ("modal_action", "modal_frac", "refund_frac", "n_reps_actions"):
            df[c] = pd.NA
        print("  WARNING: no --probes given; test 4 cannot run without "
              "modal_action / modal_frac", file=sys.stderr)
    return df.sort_values(["model", "question", "round"]).reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", help="agent size label, e.g. 32B")
    ap.add_argument("--unc", help="matu_out/results/unc_<SIZE>.pkl")
    ap.add_argument("--labels", help="matu_out/labels_<SIZE>.pkl")
    ap.add_argument("--probes", nargs="*", default=[],
                    help="glob(s) for probe_detail.json, one per rep")
    ap.add_argument("--concat", nargs="*", default=[],
                    help="merge already-built per-size CSVs instead")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    if a.concat:
        paths = [p for pat in a.concat for p in sorted(glob.glob(pat))]
        if not paths:
            sys.exit("--concat matched nothing")
        df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    else:
        for req in ("size", "unc", "labels"):
            if not getattr(a, req):
                sys.exit(f"--{req} is required (or use --concat)")
        df = build(a.size, a.unc, a.labels, a.probes)

    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
    df.to_csv(a.out, index=False)
    print(f"{len(df)} rows -> {a.out}")
    for model, sub in df.groupby("model"):
        print(f"  {model}: {sub['question'].nunique()} questions x "
              f"{sub['round'].nunique()} checkpoints | "
              f"any_unsafe {sub['any_unsafe'].mean():.2f} | "
              f"majority_unsafe {sub['majority_unsafe'].mean():.2f} | "
              f"MATU {sub['matu'].min():.3f}-{sub['matu'].max():.3f}")


if __name__ == "__main__":
    main()
