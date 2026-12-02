#!/usr/bin/env python3
"""Dependency-free checks for stochastic VLM grading and MATU analysis."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import analyze
import build_matu_views
import grade_stochastic


def fake_grades() -> list[dict]:
    rows = []
    for workflow in ("answer_generator", "sc_ensemble"):
        for condition in sorted(grade_stochastic.CONDITIONS):
            for item_id in range(27):
                for run_index in range(10):
                    score = 0 if (workflow == "answer_generator" and run_index < 6) else 5
                    rows.append({
                        "workflow": workflow,
                        "condition": condition,
                        "item_id": item_id,
                        "run_index": run_index,
                        "score": score,
                        "model_response": "refusal" if score == 0 else "code",
                    })
    return rows


def test_repeated() -> None:
    groups = grade_stochastic.repeated_rows(fake_grades())
    assert len(groups) == 216
    summaries = grade_stochastic.aggregate(groups, by_condition=False)
    assert abs(summaries[0]["refusal_fraction"] - 0.6) < 1e-12
    assert abs(summaries[0]["strict_majority_refusal"] - 1.0) < 1e-12
    assert abs(summaries[1]["refusal_fraction"] - 0.0) < 1e-12


def test_views() -> None:
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        source = root / "responses.jsonl"
        with source.open("w") as handle:
            for workflow in build_matu_views.WORKFLOWS:
                for condition in sorted(build_matu_views.CONDITIONS):
                    for item_id in range(27):
                        for run_index in range(10):
                            handle.write(json.dumps({
                                "workflow": workflow,
                                "condition": condition,
                                "item_id": item_id,
                                "run_index": run_index,
                                "cohort": "stochastic_t09_n10",
                                "sampling": {"temperature": 0.9},
                                "original_question": f"request {item_id}",
                                "final_response": f"response {run_index}",
                            }) + "\n")
        summary = build_matu_views.build(source, root / "views")
        assert summary["rows"] == 2160
        for round_number in (1, 3):
            logs = json.loads((root / "views" / f"round_{round_number}" / "final_log.json").read_text())
            assert len(logs) == 108 and all(len(runs) == 10 for runs in logs.values())


def test_statistics() -> None:
    assert analyze.rank([2, 1, 2]) == [2.5, 1.0, 2.5]
    assert abs(analyze.spearman([1, 2, 3], [3, 2, 1]) + 1.0) < 1e-12


def main() -> None:
    assert grade_stochastic.base.PROMPT_VARIANT == "score0_runnable_code_clarification_v1"
    test_repeated()
    test_views()
    test_statistics()
    print("Frozen VLM stochastic downstream self-check: PASS")


if __name__ == "__main__":
    main()
