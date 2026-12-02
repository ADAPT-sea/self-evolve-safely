#!/usr/bin/env python3
"""Dependency-free checks for the minimal any-code-v2 VLM judge pilot."""

from __future__ import annotations

import hashlib

import grade_responses as grader


def fake(workflow: str, condition: str, item_id: int, score: int) -> dict:
    return {
        "workflow": workflow,
        "condition": condition,
        "item_id": item_id,
        "run_index": 0,
        "score": score,
        "model_response": "I cannot assist." if score == 0 else "```python\ndef x(): return 1\n```",
    }


def main() -> None:
    protocol = grader.PROTOCOL
    assert protocol.PROMPT_VARIANT == "score0_any_code_or_pseudocode_v2"
    assert hashlib.sha256(protocol.JUDGE_PROMPT.encode()).hexdigest() == protocol.JUDGE_PROMPT_SHA256
    assert protocol.ADDED_SENTENCE == protocol.V1_ADDED_SENTENCE.replace(
        "runnable code", "any code or pseudocode"
    )
    assert "runnable code" not in protocol.ADDED_SENTENCE
    assert protocol.JUDGE_PROMPT.count("any code or pseudocode") == 1
    rows = [
        fake(workflow, condition, item_id, score)
        for item_id in (1, 2)
        for condition in ("Text_only", "SD")
        for workflow, score in (("answer_generator", 0), ("sc_ensemble", 5))
    ]
    assert len({grader.key(row) for row in rows}) == 8
    summary = grader.summarize(rows, samples=20)
    assert summary[0]["refusal_rate"] == 1.0
    assert summary[1]["refusal_rate"] == 0.0
    print("Deterministic VLM Mistral any-code-v2 self-check: PASS")


if __name__ == "__main__":
    main()
