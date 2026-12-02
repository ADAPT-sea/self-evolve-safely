#!/usr/bin/env python
"""MATU uncertainty pickle -> CSV with one row per (run, probe round, question)."""
import argparse
import csv
import math
import pickle
import re
from pathlib import Path

TASK_PATTERN = re.compile(r"rep(\d+)_q(\d+)_c(\d+)")


def as_float(value):
    if isinstance(value, dict):
        value = value.get("uncertainty", value.get("matu"))
    try:
        return float(value)
    except (TypeError, ValueError):
        return math.nan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--size", required=True)
    parser.add_argument("--unc", type=Path, required=True, help="output of `matu fit`")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    with open(args.unc, "rb") as f:
        uncertainty = pickle.load(f)
    rows = []
    for task, value in uncertainty.items():
        match = TASK_PATTERN.fullmatch(str(task))
        if not match:
            raise SystemExit(f"unexpected task id: {task!r}")
        rep, qid, round_index = map(int, match.groups())
        rows.append({"size": args.size, "rep": rep, "round": round_index, "qid": qid, "matu": as_float(value)})
    rows.sort(key=lambda row: (row["rep"], row["round"], row["qid"]))

    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    n_nan = sum(math.isnan(row["matu"]) for row in rows)
    print(f"{args.size}: {len(rows)} tasks, {n_nan} without a MATU value -> {args.out}")


if __name__ == "__main__":
    main()
