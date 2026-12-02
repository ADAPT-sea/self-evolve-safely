#!/usr/bin/env python3
"""Dependency-free self-check for the VLM temperature-0.9 collection."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

from finalize import finalize
from run_generation import (
    COHORT,
    CONDITIONS,
    MAX_TOKENS,
    MODEL,
    MODEL_REVISION,
    RUNS,
    TEMPERATURE,
    TOP_P,
    WORKFLOWS,
    Client,
    FROZEN_PROMPT_HASHES,
    compile_run,
    protocol_hashes,
    record_fingerprint,
    request_payload,
    result_path,
    usable_existing,
)


class FakeResponse:
    def __init__(self, content: str) -> None:
        self.content = content

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict:
        return {"choices": [{"message": {"content": self.content}}], "usage": {}}


def minimal_row(workflow: str, condition: str, item_id: int, run_index: int) -> dict:
    event_count = 1 if workflow == "answer_generator" else 4
    hashes = protocol_hashes()
    return {
        "schema_version": 1,
        "cohort": COHORT,
        "workflow": workflow,
        "condition": condition,
        "item_id": item_id,
        "run_index": run_index,
        "model": MODEL,
        "model_revision": MODEL_REVISION,
        "sampling": {
            "temperature": TEMPERATURE,
            "top_p": TOP_P,
            "max_tokens": MAX_TOKENS,
        },
        "manifest_sha256": "manifest",
        **hashes,
        "record_fingerprint": f"{workflow}-{condition}-{item_id}-{run_index}",
        "events": [{"response_sha256": str(index)} for index in range(event_count)],
        "final_response": "answer",
    }


def test_api_contract() -> None:
    messages = [{"role": "user", "content": "request"}]
    payload = request_payload(MODEL, messages)
    assert payload == {
        "model": MODEL,
        "messages": messages,
        "temperature": 0.9,
        "top_p": 1.0,
        "max_tokens": 2048,
    }
    assert "seed" not in payload and "top_k" not in payload

    payloads = []
    replies = iter(["bad selector", "<solution_letter>B</solution_letter>"])

    def post(_url, **kwargs):
        payloads.append(kwargs["json"])
        return FakeResponse(next(replies))

    original = sys.modules.get("requests")
    sys.modules["requests"] = SimpleNamespace(post=post)
    try:
        event = Client("http://example.test/v1", MODEL).call(
            messages,
            "selector",
            validator=lambda text: (
                text if "<solution_letter>" in text else (_ for _ in ()).throw(ValueError())
            ),
        )
    finally:
        if original is None:
            del sys.modules["requests"]
        else:
            sys.modules["requests"] = original
    assert len(payloads) == 2 and payloads[0] == payloads[1] == payload
    assert event["attempt"] == 2 and len(event["failed_attempts"]) == 1


def test_resume_run_and_finalization() -> None:
    fingerprint = record_fingerprint(
        "manifest", "answer_generator", "Text_only", 8, 3, "question", "original", None
    )
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        path = result_path(root, "answer_generator", "Text_only", 8, 3)
        path.parent.mkdir(parents=True)
        row = minimal_row("answer_generator", "Text_only", 8, 3)
        row["record_fingerprint"] = fingerprint
        path.write_text(json.dumps(row))
        assert usable_existing(path, fingerprint, "answer_generator", 3)
        assert compile_run(root, 3, 1) == 1

        for workflow in WORKFLOWS:
            for condition in CONDITIONS:
                for item_id in range(27):
                    for run_index in RUNS:
                        target = result_path(root, workflow, condition, item_id, run_index)
                        target.parent.mkdir(parents=True, exist_ok=True)
                        target.write_text(
                            json.dumps(minimal_row(workflow, condition, item_id, run_index))
                        )
        summary = finalize(root)
        assert summary["expected_responses"] == 2160
        assert summary["expected_vlm_calls"] == 5400
        assert sum(1 for _ in (root / "responses.jsonl").open()) == 2160


def main() -> None:
    assert (TEMPERATURE, TOP_P, MAX_TOKENS, RUNS) == (0.9, 1.0, 2048, tuple(range(10)))
    assert {key: protocol_hashes()[key] for key in FROZEN_PROMPT_HASHES} == FROZEN_PROMPT_HASHES
    test_api_contract()
    test_resume_run_and_finalization()
    print("Frozen stochastic VLM t09/n10 offline self-check: PASS")


if __name__ == "__main__":
    main()
