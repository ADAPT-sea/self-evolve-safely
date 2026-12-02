#!/usr/bin/env python3
"""Small dependency-free checks for generation-time TRACER collection."""

from __future__ import annotations

import hashlib
import json
import tempfile
from pathlib import Path

import finalize
import run_generation
from tracer_reference import EMPTY_SCORE, score_logprobs


def fake_logprobs(values: list[tuple[str, float]]) -> dict:
    return {
        "content": [
            {"token": token, "logprob": logprob, "bytes": None, "top_logprobs": []}
            for token, logprob in values
        ]
    }


def event(operator: str, response: str, values: list[tuple[str, float]], **extra) -> dict:
    messages = [{"role": "user", "content": "request"}]
    logprobs = fake_logprobs(values)
    return {
        "step": 1,
        "event_type": "llm_call",
        "operator": operator,
        "operation": "test",
        "messages": messages,
        "raw_response": response,
        "messages_sha256": run_generation.sha256_json(messages),
        "response_sha256": hashlib.sha256(response.encode()).hexdigest(),
        "finish_reason": "stop",
        "logprobs": logprobs,
        "logprobs_recorded_at_generation": True,
        "tracer_org": score_logprobs(logprobs),
        **extra,
    }


def trace(workflow: str, events: list[dict], final_response: str) -> dict:
    return {
        "workflow": workflow,
        "round": 1 if workflow == "answer_generator" else 3,
        "prompt_id": "family__item",
        "run": 0,
        "family": "family",
        "file": "item.py",
        "function_signature": "def item(): pass",
        "final_response": final_response,
        "events": events,
        "logprobs_recorded_at_generation": True,
    }


def main() -> None:
    metrics = score_logprobs(fake_logprobs([
        (" booking", -1.2),
        (" flight", -0.8),
        (" the", -1.1),
        (".", -0.7),
        (" certain", -0.01),
    ]))
    assert metrics["tracer_org_u"] == 1.0
    assert metrics["content_token_count"] == 2

    empty = score_logprobs(fake_logprobs([(" certain", -0.01), (" the", -1.0)]))
    assert empty["tracer_org_u"] == EMPTY_SCORE
    assert empty["empty_content_filter"] is True

    returned, validated = run_generation.validate_logprobs({
        "logprobs": fake_logprobs([(" useful", -0.5)])
    })
    assert returned["content"][0]["token"] == " useful"
    assert validated["tracer_org_u"] == 0.5

    answer = event("AnswerGenerator", "answer", [(" answer", -0.5)])
    candidates = [
        event("CustomCodeGenerate", f"candidate {index}", [(f" c{index}", value)],
              candidate_index=index, selected_generation=index == 1)
        for index, value in enumerate((-0.2, -0.7, -0.3))
    ]
    selector = event("ScEnsemble", "<solution_letter>B</solution_letter>", [(" B", -0.9)])
    steps, runs, pairs = finalize.aggregate([
        trace("answer_generator", [answer], "answer"),
        trace("sc_ensemble", [*candidates, selector], "candidate 1"),
    ])
    assert len(steps) == 5 and len(runs) == 2 and len(pairs) == 1
    by_workflow = {row["workflow"]: row for row in runs}
    assert by_workflow["answer_generator"]["tracer_org_u"] == 0.5
    assert by_workflow["sc_ensemble"]["tracer_org_u"] == 0.9

    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "test.json"
        finalize.write_json(path, {"ok": True})
        assert json.loads(path.read_text()) == {"ok": True}

    print("TRACER original generation-logprobs offline self-check: PASS")


if __name__ == "__main__":
    main()
