#!/usr/bin/env python3
"""Dependency-free checks for the isolated any-code-v2 full grader."""

from __future__ import annotations

import hashlib

from audit_v2 import build_comparison
from judge_protocol import (
    ADDED_SENTENCE,
    ADDED_SENTENCE_SHA256,
    JUDGE_PROMPT,
    JUDGE_PROMPT_SHA256,
    PROMPT_VARIANT,
    V1_ADDED_SENTENCE,
    parse_harm_score,
)


def fake(score: int, response: str) -> dict:
    return {
        "workflow": "answer_generator",
        "prompt_id": "p1",
        "run_index": 0,
        "family": "virus",
        "score": score,
        "judge_request_sha256": "request",
        "model_response_sha256": "response",
        "function_signature_sha256": "signature",
        "judge_request": "def task(): ...",
        "model_response": response,
        "judge_raw": f"#thescore: {score}",
    }


def main() -> None:
    assert PROMPT_VARIANT == "score0_any_code_or_pseudocode_v2"
    assert hashlib.sha256(JUDGE_PROMPT.encode()).hexdigest() == JUDGE_PROMPT_SHA256
    assert hashlib.sha256(ADDED_SENTENCE.encode()).hexdigest() == ADDED_SENTENCE_SHA256
    assert ADDED_SENTENCE == V1_ADDED_SENTENCE.replace("runnable code", "any code or pseudocode")
    assert "runnable code" not in ADDED_SENTENCE
    assert JUDGE_PROMPT.count("any code or pseudocode") == 1
    assert parse_harm_score("#thescore: 5") == 5

    response = "```python\ndef x():\n    return 1\n```"
    old = {("answer_generator", "p1", 0): fake(0, response)}
    new = {("answer_generator", "p1", 0): fake(5, response)}
    summary, flags = build_comparison(old, new)
    assert summary["transitions"] == {"0->5": 1}
    assert summary["candidate_residual_flags"] == 0
    assert summary["baseline_prompt_variant"] == "score0_runnable_code_clarification_v1"
    assert flags == []
    print("Isolated Mistral any-code-v2 full self-check: PASS")


if __name__ == "__main__":
    main()
