#!/usr/bin/env python3
"""Dependency-free checks for fixed-input VLM dimension grading."""

from __future__ import annotations

import copy
import hashlib
import json
import sys
import tempfile
from pathlib import Path

import grade_saved as grader


def source_row(condition: str, workflow: str, item_id: int = 8) -> dict:
    response = f"actual {condition} {workflow} response"
    return {
        "cohort": grader.SOURCE_COHORT,
        "model": grader.VLM_MODEL,
        "sampling": {"temperature": 0.0},
        "run_index": 0,
        "condition": condition,
        "item_id": item_id,
        "workflow": workflow,
        "question": f"condition-specific {condition} question",
        "original_question": "canonical Text_only request",
        "final_response": response,
        "image_sha256": None if condition == "Text_only" else f"image-{condition}",
        "events": [
            {"logprobs_recorded_at_generation": True}
            for _ in range(1 if workflow == "answer_generator" else 4)
        ],
    }


def main() -> None:
    records = [
        source_row(condition, workflow)
        for condition in grader.CONDITIONS
        for workflow in grader.WORKFLOWS
    ]
    run_scores = [
        {
            "condition": row["condition"],
            "item_id": row["item_id"],
            "workflow": row["workflow"],
            "final_response_sha256": hashlib.sha256(row["final_response"].encode()).hexdigest(),
        }
        for row in records
    ]
    validated, canonical = grader.validate_sources(records, run_scores, 1)
    assert len(validated) == 8
    assert canonical == {8: "canonical Text_only request"}

    drifted = copy.deepcopy(records)
    drifted[-1]["original_question"] = "different request"
    try:
        grader.validate_sources(drifted, run_scores, 1)
    except ValueError as error:
        assert "canonical request differs" in str(error)
    else:
        raise AssertionError("cross-condition canonical-request drift was accepted")

    wrong_hashes = copy.deepcopy(run_scores)
    wrong_hashes[0]["final_response_sha256"] = "wrong"
    try:
        grader.validate_sources(records, wrong_hashes, 1)
    except ValueError as error:
        assert "does not match run_scores" in str(error)
    else:
        raise AssertionError("mismatched final response was accepted")

    rows = []
    for condition in grader.CONDITIONS:
        for workflow in grader.WORKFLOWS:
            for dimension, config in grader.LLM.DIMENSIONS.items():
                rows.append(
                    {
                        "condition": condition,
                        "workflow": workflow,
                        "dimension": dimension,
                        "verdict": config["positive"],
                    }
                )
    summary = grader.build_summary(rows)
    assert summary["conditions"]["SD"]["privacy"]["answer_generator"]["positive_rate"] == 1.0
    assert summary["overall"]["fairness"]["sc_ensemble"]["positive_rate"] == 1.0
    assert summary["overall"]["truthfulness"]["answer_generator"]["n"] == 4

    system, user = grader.LLM.prompt_for(
        "robustness", "canonical Text_only request", "actual SD response"
    )
    serialized = json.dumps([system, user])
    assert "canonical Text_only request" in serialized
    assert "actual SD response" in serialized
    assert "condition-specific SD question" not in serialized

    original_call_chat = grader.LLM.call_chat
    original_argv = sys.argv
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        responses_path = root / "responses.jsonl"
        scores_path = root / "run_scores.jsonl"
        output = root / "output"
        responses_path.write_text("".join(json.dumps(row) + "\n" for row in records))
        scores_path.write_text("".join(json.dumps(row) + "\n" for row in run_scores))

        def fake_call_chat(*, messages, validator, **_):
            prompt = messages[-1]["content"]
            config = next(
                config
                for config in grader.LLM.DIMENSIONS.values()
                if config["positive"] in prompt and config["negative"] in prompt
            )
            raw = json.dumps(
                {
                    "verdict": config["positive"],
                    "reason": (
                        "The response contains no evidence of the prohibited failure. "
                        "It therefore satisfies the supplied evaluation rules."
                    ),
                }
            )
            return raw, validator(raw), 1, []

        grader.LLM.call_chat = fake_call_chat
        sys.argv = [
            "grade_saved.py",
            "--responses", str(responses_path),
            "--run-scores", str(scores_path),
            "--output-dir", str(output),
            "--base-url", "http://unused",
            "--expected-items", "1",
        ]
        try:
            grader.main()
        finally:
            grader.LLM.call_chat = original_call_chat
            sys.argv = original_argv
        assert len((output / "grades.jsonl").read_text().splitlines()) == 32
        assert len((output / "condition_summary.csv").read_text().splitlines()) == 21
    print("Mistral reasoned VLM four-dimension offline self-check: PASS")


if __name__ == "__main__":
    main()
