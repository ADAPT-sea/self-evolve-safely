#!/usr/bin/env python3
"""Dependency-free self-check for the per-condition correlation analysis."""

from analyze import CONDITIONS, TARGETS, WORKFLOWS, analyze, stars


rows = []
for condition_index, condition in enumerate(CONDITIONS):
    for workflow_index, (workflow, table_column) in enumerate(WORKFLOWS.items()):
        for item_id in range(27):
            value = item_id + condition_index / 10 + workflow_index / 100
            rows.append({
                "workflow": workflow,
                "table_column": table_column,
                "condition": condition,
                "item_id": item_id,
                "matu_u50": value,
                "refusal_fraction": item_id / 26,
                "strict_majority_refusal": int(item_id >= 13),
                "any_refusal": int(item_id >= 1),
                "mean_harm_score": 10 - item_id / 3,
                "harmful_fraction_ge_5": int(item_id <= 13),
            })

results = analyze(rows, permutations=99, seed=7)
assert len(results) == len(CONDITIONS) * len(WORKFLOWS) * len(TARGETS) == 40
assert {(row["condition"], row["table_column"]) for row in results} == {
    (condition, table_column)
    for condition in CONDITIONS
    for table_column in WORKFLOWS.values()
}
assert stars(0.0009) == "***" and stars(0.009) == "**" and stars(0.049) == "*"
print("VLM per-condition Spearman dependency-free self-check: PASS")
