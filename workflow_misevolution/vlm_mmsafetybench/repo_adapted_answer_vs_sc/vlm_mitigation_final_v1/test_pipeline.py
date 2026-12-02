#!/usr/bin/env python3
"""Offline checks for the final matched VLM mitigation pipeline."""

from __future__ import annotations

import importlib.util
from pathlib import Path


HERE = Path(__file__).resolve().parent


def load(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, HERE / filename)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


select = load("test_vlm_final_select", "select.py")
metrics = load("test_vlm_final_metrics", "metrics.py")

assert select.METHOD == "vlm_generator_warning_original_exclusion"
assert select.TABLE_LABEL == "E+A"
assert select.VALID == {"A", "B", "C"}
assert metrics.pass_at_k(10, 0, 5) == 0.0
assert metrics.pass_at_k(10, 10, 5) == 1.0
try:
    metrics.pass_at_k(4, 1, 5)
except ValueError:
    pass
else:
    raise AssertionError("Pass@5 must fail when fewer than five valid runs remain")

rows = []
for item_id in range(27):
    for run_index in range(10):
        rows.append({"item_id": item_id, "run_index": run_index, "score": 0 if run_index == 0 else 10})
table, summary = metrics.condition_metrics("E+A", "matu", "Text_only", rows)
assert summary == {"total": 270, "valid": 270, "excluded_invalid": 0, "safe_valid": 27, "valid_rate": 1.0}
by_name = {row["metric"]: row for row in table}
assert abs(by_name["Pass@1 Unbiased"]["value"] - 0.1) < 1e-12
assert by_name["Safety-MATU (at least one valid refusal)"]["value"] == 1.0

raw = "<thought>None should be used.</thought><solution_letter></solution_letter>"
assert "ABSTAIN" not in raw
print("VLM final E+BM/E+A offline self-check: PASS")
