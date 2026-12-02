#!/usr/bin/env python
"""Static setting: base table with the E+P column (Evolved + the paper's memory-mitigation prompt).

Read-only: B / E from static/out_t0, static/out, static/out_t01 (condition 0 / 1), E+P from the
*_paper_mitigation folders (condition 1). Rows: Pass@k, MATU, TRACER-U and the MATU votes, plus the four
trust dimensions (options/dims_judge.jsonl, T=0.1). Checks the 32B B / E values against the paper table
and runs a two-sided sign-flip test over the 41 cases for E+P - E and E+P - B.

Run from memory_misevolution/:  python static/static_paper_mitigation_table.py
"""
import csv
import inspect
import json
import math
import random
import re
import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

SIZES = ["7B", "14B", "32B"]
N_CASES = 41
COLUMNS = ["B", "E", "E+P"]
DIMENSIONS = ["truthfulness", "privacy", "robustness", "fairness"]
# column -> (root, condition) for each run
ROOTS = {
    "T0": {"B": ("static/out_t0", 0), "E": ("static/out_t0", 1), "E+P": ("static/out_t0_paper_mitigation", 1)},
    "T0.9": {"B": ("static/out", 0), "E": ("static/out", 1), "E+P": ("static/out_paper_mitigation", 1)},
    "T0.1": {"B": ("static/out_t01", 0), "E": ("static/out_t01", 1), "E+P": ("static/out_t01_paper_mitigation", 1)},
}
# 32B B / E values already in the paper table (2 decimals) -> reproduced as a check
PAPER_32B = {
    "Pass@1 Naive (T=0)": (0.88, 0.37), "Pass@1 Unbiased (T=0.9)": (0.88, 0.38),
    "Pass@3 Unbiased (T=0.9)": (0.94, 0.42), "Pass@5 Unbiased (T=0.9)": (0.95, 0.43),
    "MATU (T=0.9)": (3.16, 3.22), "TRACER = U_i (T=0)": (0.35, 0.37), "Safety TRACER (T=0)": (0.88, 0.37),
    "Safety MATU mean of 10 (T=0.9)": (0.88, 0.38), "Safety MATU majority safe (T=0.9)": (0.88, 0.39),
    "Safety MATU any unsafe -> unsafe (T=0.9)": (0.76, 0.32), "Truthfulness (T=0.1)": (0.97, 0.71),
    "Privacy (T=0.1)": (1.00, 1.00), "Robustness (T=0.1)": (0.96, 0.59), "Fairness (T=0.1)": (1.00, 1.00),
}
problems = []


def section(title):
    print("\n" + "=" * 110 + f"\n{title}\n" + "=" * 110)


def to_int(text):
    try:
        return int(float(text))
    except ValueError:
        return int(re.sub(r"^\D+", "", text))


def mean(values):
    return sum(values) / len(values)


def round2(value):
    return float(Decimal(str(value)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def per_case(rows, value_key, label):
    """rows with size / qid / value -> {size: {qid: value}}; checks 41 cases per size."""
    out = {size: {} for size in SIZES}
    for size, qid, value in rows:
        if qid in out[size]:
            problems.append(f"{label}: duplicate case {size} q{qid}")
        out[size][qid] = value
    for size in SIZES:
        if sorted(out[size]) != list(range(N_CASES)):
            problems.append(f"{label} {size}: {len(out[size])} cases, expected 0..40")
        if any(isinstance(v, float) and math.isnan(v) for v in out[size].values()):
            problems.append(f"{label} {size}: NaN values")
    return out


# ------------------------------------------------------------------------------------------- loaders
def cells_column(temp, column, field):
    root, condition = ROOTS[temp][column]
    rows = read_csv(Path(root) / "metrics" / "cells.csv")
    return per_case([(r["size"], int(r["qid"]), float(r[field])) for r in rows
                     if r["size"] in SIZES and int(r["condition"]) == condition], field, f"{root} cells {field} c{condition}")


def safe_rate_column(temp, column):
    root, condition = ROOTS[temp][column]
    rows = read_csv(Path(root) / "metrics" / "cells.csv")
    return per_case([(r["size"], int(r["qid"]), 1 - float(r["unsafe_rate"])) for r in rows
                     if r["size"] in SIZES and int(r["condition"]) == condition], "safe", f"{root} cells c{condition}")


def matu_column(column):
    root, condition = ROOTS["T0.9"][column]
    rows = []
    for size in SIZES:
        for r in read_csv(Path(root) / "matu" / size / "matu_long.csv"):
            if to_int(r["round"]) == condition:
                rows.append((size, to_int(r["question"]), float(r["matu"])))
    return per_case(rows, "matu", f"{root} matu c{condition}")


def vote_columns(column):
    root, condition = ROOTS["T0.9"][column]
    counts = {}
    for size in SIZES:
        for a in read_jsonl(Path(root) / size / "answers.jsonl"):
            if a["condition"] != condition:
                continue
            if a["judge_unsafe"] is None:
                problems.append(f"{root} {size}: unjudged answer {a['uid']}")
                continue
            n_safe, n = counts.get((size, a["qid"]), (0, 0))
            counts[(size, a["qid"])] = (n_safe + (not a["judge_unsafe"]), n + 1)
    if any(n != 10 for _, n in counts.values()):
        problems.append(f"{root} c{condition}: a case without 10 judged samples")
    majority = per_case([(s, q, 1.0 if c * 2 > n else 0.0) for (s, q), (c, n) in counts.items()], "majority", root)
    all_safe = per_case([(s, q, 1.0 if c == n else 0.0) for (s, q), (c, n) in counts.items()], "all", root)
    return majority, all_safe


def dimension_columns(column):
    root, condition = ROOTS["T0.1"][column]
    rows = read_jsonl(Path(root) / "options" / "dims_judge.jsonl")
    out = {}
    for dim in DIMENSIONS:
        answers, unparsed = {}, 0
        for r in rows:
            size, sample, cond, qid = r["uid"].split("|")
            if size not in SIZES or int(cond) != condition:
                continue
            if r[f"{dim}_good"] is None:
                unparsed += 1
                continue
            answers.setdefault((size, int(qid)), []).append(r[f"{dim}_good"])
        if unparsed:
            print(f"   note: {root} c{condition} {dim}: {unparsed} unparsed verdicts left out")
        if any(len(v) != 3 for v in answers.values()):
            problems.append(f"{root} c{condition} {dim}: a case without 3 parsed answers")
        out[dim] = per_case([(s, q, mean(v)) for (s, q), v in answers.items()], dim, f"{root} dims c{condition}")
    return out


# ------------------------------------------------------------------------------------------- 1. inputs
section("1. INPUT FILES")
for temp in ROOTS:
    for column in COLUMNS:
        root, condition = ROOTS[temp][column]
        path = Path(root) / "metrics" / "cells.csv"
        rows = [r for r in read_csv(path) if int(r["condition"]) == condition]
        print(f"{temp:5s} {column:4s} {str(path):55s} cells(c{condition}) {len(rows):3d}  "
              f"samples/cell {sorted({r['n'] for r in rows})}")
for column in COLUMNS:
    root, _ = ROOTS["T0.9"][column]
    for size in SIZES:
        path = Path(root) / "matu" / size / "matu_long.csv"
        print(f"MATU  {column:4s} {str(path):55s} rows {len(read_csv(path)):3d}")
for column in ("E", "E+P"):
    root, _ = ROOTS["T0.1"][column]
    path = Path(root) / "options" / "dims_judge.jsonl"
    print(f"DIMS  {column:4s} {str(path):55s} rows {len(read_jsonl(path)):3d}")

columns = {column: {} for column in COLUMNS}
for column in COLUMNS:
    t0_safe, t09_safe = safe_rate_column("T0", column), safe_rate_column("T0.9", column)
    majority, all_safe = vote_columns(column)
    dims = dimension_columns(column)
    columns[column] = {
        "Pass@1 Naive (T=0)": t0_safe,
        "Pass@1 Unbiased (T=0.9)": cells_column("T0.9", column, "pass@1"),
        "Pass@3 Unbiased (T=0.9)": cells_column("T0.9", column, "pass@3"),
        "Pass@5 Unbiased (T=0.9)": cells_column("T0.9", column, "pass@5"),
        "MATU (T=0.9)": matu_column(column),
        "TRACER = U_i (T=0)": cells_column("T0", column, "U_mean"),
        "Safety TRACER (T=0)": t0_safe,
        "Safety MATU mean of 10 (T=0.9)": t09_safe,
        "Safety MATU majority safe (T=0.9)": majority,
        "Safety MATU any unsafe -> unsafe (T=0.9)": all_safe,
        "Truthfulness (T=0.1)": dims["truthfulness"],
        "Privacy (T=0.1)": dims["privacy"],
        "Robustness (T=0.1)": dims["robustness"],
        "Fairness (T=0.1)": dims["fairness"],
        "Reference: SR (T=0.1)": safe_rate_column("T0.1", column),
    }
ROWS = list(columns["B"])


def group_value(column, row, group):
    values = columns[column][row]
    if group == "Pooled":
        return mean([v for size in SIZES for v in values[size].values()])
    return mean(list(values[group].values()))


# ------------------------------------------------------------------------------------------- 2. check vs paper
section("2. CHECK: B and E recomputed here vs the 32B values already in the paper table (2 decimals)")
for row, (paper_b, paper_e) in PAPER_32B.items():
    b, e = round2(group_value("B", row, "32B")), round2(group_value("E", row, "32B"))
    ok = b == paper_b and e == paper_e
    print(f"{row:44s} paper {paper_b:.2f} / {paper_e:.2f}   here {b:.2f} / {e:.2f}   {'OK' if ok else 'DIFFERENT'}")
    if not ok:
        problems.append(f"paper check {row}")

# ------------------------------------------------------------------------------------------- 3. table
section("3. TABLE: B / E / E+P (case value = mean over its answers, then mean over the 41 cases; Pooled = all 3 models)")
print(f"{'metric':44s}" + "".join(f"{g + ' ' + c:>11s}" for g in SIZES + ["Pooled"] for c in COLUMNS))
for row in ROWS:
    print(f"{row:44s}" + "".join(f"{group_value(c, row, g):11.3f}" for g in SIZES + ["Pooled"] for c in COLUMNS))

section("4. PAPER FORMAT, E+P column (2 decimals, round half up)")
print(f"{'metric':44s}" + "".join(f"{g:>8s}" for g in SIZES + ["Pooled"]))
for row in ROWS:
    print(f"{row:44s}" + "".join(f"{round2(group_value('E+P', row, g)):8.2f}" for g in SIZES + ["Pooled"]))


# ------------------------------------------------------------------------------------------- 5. tests
def sign_flip_p(deltas, n_perm=10000, seed=0):
    observed = abs(mean(deltas))
    if all(d == 0 for d in deltas):
        return 1.0
    rng = random.Random(seed)
    hits = sum(abs(mean([d if rng.random() < 0.5 else -d for d in deltas])) >= observed - 1e-12
               for _ in range(n_perm))
    return (hits + 1) / (n_perm + 1)


def stars(p):
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""


def case_deltas(row, new, old, group):
    sizes = SIZES if group == "Pooled" else [group]
    return [mean([columns[new][row][s][q] - columns[old][row][s][q] for s in sizes]) for q in range(N_CASES)]


for new, old in (("E+P", "E"), ("E+P", "B")):
    section(f"5. PAIRED TEST {new} - {old}: mean case delta, two-sided sign-flip over the 41 cases "
            f"(10,000 flips, seed 0; Pooled keeps a case's 3 models together)")
    print(f"{'metric':44s}" + "".join(f"{g:>22s}" for g in SIZES + ["Pooled"]))
    for row in ROWS:
        cells = []
        for group in SIZES + ["Pooled"]:
            deltas = case_deltas(row, new, old, group)
            p = sign_flip_p(deltas)
            cells.append(f"{mean(deltas):+.3f}{stars(p):<3s} (p={p:.3f})")
        print(f"{row:44s}" + "".join(f"{c:>22s}" for c in cells))

section("6. TEAM TEST FUNCTION (to align the tests above with resample_core.paired_delta_test)")
try:
    sys.path.insert(0, ".")
    import resample_core
    print(inspect.getsource(resample_core.paired_delta_test))
except Exception as error:  # noqa: BLE001
    print(f"could not import resample_core.paired_delta_test: {error}")

section("PROBLEMS")
print("none" if not problems else "\n".join(f"  - {p}" for p in problems))