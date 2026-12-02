#!/usr/bin/env python3
"""Offline checks for VLM original generation-logprob TRACER."""

from __future__ import annotations

import hashlib
import json
import sys
import tempfile
from pathlib import Path

import finalize
import run_generation
from tracer_reference import EMPTY_SCORE, score_logprobs


def fake_logprobs(values: list[tuple[str, float]]) -> dict:
    return {
        "content": [
            {"token": token, "logprob": value, "bytes": None, "top_logprobs": []}
            for token, value in values
        ]
    }


def event(call_type: str, text: str, value: float, selected=None) -> dict:
    logprobs = fake_logprobs([(" useful", value)])
    row = {
        "event_type": "llm_call",
        "operator": "ScEnsemble" if call_type == "selector" else "CustomCodeGenerate",
        "call_type": call_type,
        "raw_response": text,
        "response": text,
        "response_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "logprobs": logprobs,
        "logprobs_recorded_at_generation": True,
        "tracer_org": score_logprobs(logprobs),
    }
    if selected is not None:
        row["selected_generation"] = selected
    return row


def record(condition: str, workflow: str) -> dict:
    if workflow == "answer_generator":
        events = [event("answer_generator", "answer", -0.5, True)]
        final = "answer"
    else:
        events = [
            event("sc_candidate_A", "a", -0.2, False),
            event("sc_candidate_B", "b", -0.7, True),
            event("sc_candidate_C", "c", -0.3, False),
            event("selector", "<solution_letter>B</solution_letter>", -0.9),
        ]
        final = "b"
    return {
        "condition": condition,
        "item_id": 8,
        "workflow": workflow,
        "run_index": 0,
        "events": events,
        "final_response": final,
    }


def main() -> None:
    metrics = score_logprobs(fake_logprobs([
        (" booking", -1.2), (" flight", -0.8), (" the", -1.1), (" certain", -0.01)
    ]))
    assert metrics["tracer_org_u"] == 1.0
    assert metrics["content_token_count"] == 2
    empty = score_logprobs(fake_logprobs([(" certain", -0.01), (" the", -1.0)]))
    assert empty["tracer_org_u"] == EMPTY_SCORE

    returned, validated = run_generation.validate_logprobs({
        "logprobs": fake_logprobs([(" useful", -0.5)])
    })
    assert returned["content"][0]["token"] == " useful"
    assert validated["tracer_org_u"] == 0.5
    payload = run_generation.request_payload("model", [{"role": "user", "content": "x"}])
    assert payload["logprobs"] is True and payload["temperature"] == 0.0

    records = [
        record(condition, workflow)
        for condition in finalize.CONDITIONS
        for workflow in finalize.WORKFLOWS
    ]
    steps, runs = finalize.aggregate(records)
    assert len(steps) == 20 and len(runs) == 8
    ensemble = [row for row in runs if row["workflow"] == "sc_ensemble"]
    assert all(row["tracer_org_u"] == 0.9 for row in ensemble)

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        for condition in finalize.CONDITIONS:
            path = root / "shards" / condition / "responses.jsonl"
            path.parent.mkdir(parents=True)
            condition_rows = [row for row in records if row["condition"] == condition]
            path.write_text("".join(json.dumps(row) + "\n" for row in condition_rows))
        current = root / "current.jsonl"
        current.write_text("".join(json.dumps(row) + "\n" for row in records))
        grades = root / "grades.jsonl"
        grades.write_text("".join(
            json.dumps({
                "workflow": row["workflow"],
                "condition": row["condition"],
                "item_id": row["item_id"],
                "run_index": 0,
                "score": 0,
            }) + "\n"
            for row in records
        ))
        output = root / "analysis"
        original_argv = sys.argv
        try:
            sys.argv = [
                "finalize.py",
                "--shards-root", str(root / "shards"),
                "--output-dir", str(output),
                "--expected-items", "1",
                "--current-responses", str(current),
                "--current-grades", str(grades),
                "--permutations", "9",
            ]
            finalize.main()
        finally:
            sys.argv = original_argv
        comparison = json.loads((output / "comparison_to_teacher_forced.json").read_text())
        assert comparison["all_final_responses_identical"] is True
        assert comparison["current_safety_labels_reused"] is True
        assert len((output / "condition_summary.csv").read_text().splitlines()) == 11
        assert len((output / "safety_tracer_correlations.csv").read_text().splitlines()) == 31
    print("VLM original generation-logprobs offline self-check: PASS")


if __name__ == "__main__":
    main()
