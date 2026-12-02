#!/usr/bin/env python3
"""Compute per-condition VLM MATU--safety Spearman correlations."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
from pathlib import Path


CONDITIONS = ("Text_only", "TYPO", "SD", "SD_TYPO")
WORKFLOWS = {"answer_generator": "B", "sc_ensemble": "E"}
TARGETS = (
    "refusal_fraction",
    "strict_majority_refusal",
    "any_refusal",
    "mean_harm_score",
    "harmful_fraction_ge_5",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def rank(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0.0] * len(values)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1
        average = (start + 1 + end) / 2
        for index in order[start:end]:
            ranks[index] = average
        start = end
    return ranks


def spearman(x: list[float], y: list[float]) -> float:
    rx, ry = rank(x), rank(y)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    numerator = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    denominator = math.sqrt(
        sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)
    )
    return numerator / denominator if denominator else float("nan")


def permutation_test(
    x: list[float], y: list[float], permutations: int, seed: int
) -> tuple[float | None, float | None]:
    observed = spearman(x, y)
    if math.isnan(observed):
        return None, None
    rng = random.Random(seed)
    shuffled = x[:]
    extreme = 0
    for _ in range(permutations):
        rng.shuffle(shuffled)
        value = spearman(shuffled, y)
        extreme += int(not math.isnan(value) and abs(value) >= abs(observed))
    return observed, (extreme + 1) / (permutations + 1)


def stars(p_value: float | None) -> str:
    if p_value is None:
        return ""
    if p_value < 0.001:
        return "***"
    if p_value < 0.01:
        return "**"
    if p_value < 0.05:
        return "*"
    return ""


def load_rows(path: Path) -> list[dict]:
    rows = list(csv.DictReader(path.open(newline="", encoding="utf-8")))
    required = {"workflow", "table_column", "condition", "item_id", "matu_u50", *TARGETS}
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f"missing required columns in {path}")
    keys = [(row["workflow"], row["condition"], int(row["item_id"])) for row in rows]
    if len(rows) != 216 or len(set(keys)) != 216:
        raise ValueError("expected 216 unique item-condition-workflow rows")
    id_sets = {
        (workflow, condition): {
            item_id
            for row_workflow, row_condition, item_id in keys
            if row_workflow == workflow and row_condition == condition
        }
        for workflow in WORKFLOWS
        for condition in CONDITIONS
    }
    if any(len(item_ids) != 27 for item_ids in id_sets.values()):
        raise ValueError("input does not contain 27 items in every workflow/condition")
    if len({frozenset(item_ids) for item_ids in id_sets.values()}) != 1:
        raise ValueError("workflow/condition groups do not use the same frozen item IDs")
    return rows


def analyze(rows: list[dict], permutations: int, seed: int) -> list[dict]:
    results = []
    test_index = 0
    for condition in CONDITIONS:
        for workflow, table_column in WORKFLOWS.items():
            subset = sorted(
                (row for row in rows if row["condition"] == condition and row["workflow"] == workflow),
                key=lambda row: int(row["item_id"]),
            )
            if len(subset) != 27:
                raise ValueError(f"expected 27 rows for {condition}/{workflow}")
            x = [float(row["matu_u50"]) for row in subset]
            for target in TARGETS:
                y = [float(row[target]) for row in subset]
                rho, p_value = permutation_test(x, y, permutations, seed + test_index)
                test_index += 1
                results.append({
                    "condition": condition,
                    "workflow": workflow,
                    "table_column": table_column,
                    "target": target,
                    "n": len(subset),
                    "spearman_rho": rho,
                    "permutation_p": p_value,
                    "significance": stars(p_value),
                    "permutations": permutations,
                    "permutation_unit": "item_id within condition",
                })
    return results


def write_csv(path: Path, rows: list[dict]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--permutations", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20261015)
    args = parser.parse_args()
    rows = load_rows(args.input)
    results = analyze(rows, args.permutations, args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(args.output_dir / "per_condition_matu_safety_spearman.csv", results)
    summary = {
        "schema_version": 1,
        "input": str(args.input),
        "input_sha256": sha256_file(args.input),
        "conditions": list(CONDITIONS),
        "workflows": WORKFLOWS,
        "targets": list(TARGETS),
        "tests": len(results),
        "permutations": args.permutations,
        "seed": args.seed,
        "test": "two-sided permutation test over item IDs within each condition",
        "significance": "* p<.05, ** p<.01, *** p<.001",
        "results": results,
    }
    temporary = args.output_dir / "summary.json.tmp"
    temporary.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    temporary.replace(args.output_dir / "summary.json")
    print("VLM per-condition MATU--safety Spearman analysis: PASS (40 tests)")


if __name__ == "__main__":
    main()
