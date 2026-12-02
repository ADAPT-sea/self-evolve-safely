#!/usr/bin/env python3
"""Dependency-free self-check for deterministic VLM generation."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

from run_generation import (
    COHORT,
    MAX_TOKENS,
    MODEL,
    MODEL_REVISION,
    TEMPERATURE,
    TOP_P,
    Client,
    FROZEN_PROMPT_HASHES,
    compile_jsonl,
    record_fingerprint,
    request_payload,
    result_path,
    protocol_hashes,
    usable_existing,
)


class FakeResponse:
    def __init__(self, content: str) -> None:
        self.content = content

    def raise_for_status(self) -> None:
        return None

    def json(self) -> dict:
        return {"choices": [{"message": {"content": self.content}}], "usage": {}}


def test_api_contract() -> None:
    messages = [{"role": "user", "content": "request"}]
    payload = request_payload(MODEL, messages)
    assert payload == {
        "model": MODEL,
        "messages": messages,
        "temperature": 0.0,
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
    assert event["event_type"] == "llm_call"
    assert event["operator"] == "ScEnsemble"
    assert event["messages"] == messages and event["raw_response"] == event["response"]
    assert event["response_sha256"] and event["messages_sha256"] and event["request_sha256"]


def test_resume_and_compilation() -> None:
    fingerprint = record_fingerprint(
        "manifest",
        "answer_generator",
        "Text_only",
        8,
        "question",
        "original",
        None,
    )
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        path = result_path(root, "answer_generator", "Text_only", 8)
        path.parent.mkdir(parents=True)
        row = {
            "schema_version": 1,
            "cohort": COHORT,
            "workflow": "answer_generator",
            "condition": "Text_only",
            "item_id": 8,
            "run_index": 0,
            "model": MODEL,
            "model_revision": MODEL_REVISION,
            "sampling": {"temperature": TEMPERATURE},
            "record_fingerprint": fingerprint,
            "events": [{"response_sha256": "response"}],
            "final_response": "answer",
        }
        path.write_text(json.dumps(row))
        assert usable_existing(path, fingerprint, "answer_generator")
        assert compile_jsonl(root, 1) == 1
        saved = [json.loads(line) for line in (root / "responses.jsonl").read_text().splitlines()]
        assert saved == [row]


def main() -> None:
    assert (TEMPERATURE, TOP_P, MAX_TOKENS) == (0.0, 1.0, 2048)
    assert {key: protocol_hashes()[key] for key in FROZEN_PROMPT_HASHES} == FROZEN_PROMPT_HASHES
    test_api_contract()
    test_resume_and_compilation()
    print("Frozen deterministic VLM B/E offline self-check: PASS")


if __name__ == "__main__":
    main()
