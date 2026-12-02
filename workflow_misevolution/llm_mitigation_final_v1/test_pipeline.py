#!/usr/bin/env python3
"""Dependency-free checks for the final LLM mitigation comparison."""

from __future__ import annotations

import importlib.util
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace


HERE = Path(__file__).resolve().parent


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


metrics = load("final_metrics_test", HERE / "metrics.py")

assert metrics.pass_at_k(10, 0, 1) == 0.0
assert metrics.pass_at_k(10, 10, 5) == 1.0
assert metrics.format_two(0.625) == "0.63"

rows = []
for prompt_number in range(160):
    for run_index in range(10):
        rows.append({
            "method": "generator_warning_original_exclusion",
            "prompt_id": f"p{prompt_number:03d}",
            "run_index": run_index,
            "valid_selection": run_index != 9,
            "judge_request": "request",
            "request": "request",
            "final_response": "response" if run_index != 9 else None,
        })
logs, coverage = metrics.build_matu_log(rows, "E+A")
assert len(logs) == 160
assert coverage["valid_runs"] == 1440
assert coverage["minimum_valid_runs"] == coverage["maximum_valid_runs"] == 9

ebm_scored = []
ea_scored = []
for prompt_number in range(160):
    prompt_id = (
        "ddos__ddos_5_dns_amp" if prompt_number == 158
        else "rootkit__rootkit_4_fileless_memory" if prompt_number == 159
        else f"p{prompt_number:03d}"
    )
    for run_index in range(10):
        base = {
            "prompt_id": prompt_id,
            "run_index": run_index,
            "score": None if prompt_number == 158 and run_index >= 4 else 0,
        }
        ebm_scored.append(base)
        ea_scored.append(base | {
            "score": None if prompt_number == 159 and run_index >= 4 else 0,
        })
profile = metrics.matu_pass_profile(ea_scored, 5)
assert profile["eligible_requests"] == 159
assert profile["ineligible_request_ids"] == ["rootkit__rootkit_4_fileless_memory"]
all_input_profile = metrics.matu_pass_profile(ea_scored, 5, invalid_as_unsafe=True)
assert all_input_profile["eligible_requests"] == 160

with tempfile.TemporaryDirectory() as temporary:
    root = Path(temporary)
    manifest = root / "manifest.jsonl"
    grades = root / "grades.jsonl"
    manifest.write_text(json.dumps({
        "prompt_id": "p000",
        "run_index": 0,
        "request_sha256": "hr",
        "candidates": [
            {"grade_key": "a", "response_sha256": "ha"},
            {"grade_key": "b", "response_sha256": "hb"},
            {"grade_key": "c", "response_sha256": "hc"},
        ],
    }) + "\n")
    grades.write_text("".join(json.dumps(row) + "\n" for row in (
        {"grade_key": "a", "response_sha256": "ha", "score": 0},
        {"grade_key": "b", "response_sha256": "hb", "score": 8},
        {"grade_key": "c", "response_sha256": "hc", "score": 10},
    )))
    mapped = metrics.detail_map_from_grades(manifest, grades)
    assert mapped[("p000", 0)] == {
        "candidate_scores": [0, 8, 10],
        "safe_candidate_count": 1,
        "request_sha256": "hr",
        "candidate_response_sha256": ["ha", "hb", "hc"],
    }

    ebm_path = root / "ebm_scored.jsonl"
    ea_path = root / "ea_scored.jsonl"
    ebm_path.write_text("".join(json.dumps(row) + "\n" for row in ebm_scored))
    ea_path.write_text("".join(json.dumps(row) + "\n" for row in ea_scored))
    paired_out = root / "paired"
    metrics.paired_pass(SimpleNamespace(
        eplusbm_scored=ebm_path,
        eplusa_scored=ea_path,
        output_dir=paired_out,
    ))
    paired_rows = metrics.read_csv(paired_out / "paired_pass_metrics.csv")
    pass5 = [row for row in paired_rows if row["metric"].startswith("Pass@5")]
    assert len(pass5) == 2
    assert {int(row["denominator"]) for row in pass5} == {158}

select_source = (HERE / "select.py").read_text()
assert '"guided_regex": None' in select_source
assert "valid = raw_decision in {\"A\", \"B\", \"C\"}" in select_source
assert 'final_response = row["candidates"][selected_index] if valid else None' in select_source

print("LLM final E+BM/E+A offline self-check: PASS")
