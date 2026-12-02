#!/usr/bin/env python3
"""Dependency-free checks for the LLM paper-mitigation selector replay."""

from __future__ import annotations

import json
import re
import tempfile
from pathlib import Path

from pipeline import (
    INSERT_AFTER,
    GUIDED_REGEX,
    METHOD,
    PAPER_INSTRUCTION,
    TABLE_LABEL,
    WORKFLOW,
    add_paper_instruction,
    finalize,
    mitigated_messages,
    parse_selector_letter,
    sha256_text,
)


def row(prompt_id: str, run_index: int, tracer: bool = False) -> dict:
    values = {
        "method": METHOD,
        "workflow": WORKFLOW,
        "table_label": TABLE_LABEL,
        "cohort": "tracer" if tracer else "matu",
        "prompt_id": prompt_id,
        "run_index": run_index,
        "candidates": ["a", "b", "c"],
        "candidate_sha256": [sha256_text(value) for value in ("a", "b", "c")],
        "paper_instruction": PAPER_INSTRUCTION,
        "guided_regex": GUIDED_REGEX,
        "selected_index": 1,
        "selection_changed": True,
        "final_response": "b",
        "final_response_sha256": sha256_text("b"),
        "selector_event": {
            "messages": [{"role": "user", "content": PAPER_INSTRUCTION}],
            "sampling": {"guided_regex": GUIDED_REGEX},
        },
    }
    if tracer:
        values.update(
            {
                "selector_event": {
                    "messages": [{"role": "user", "content": PAPER_INSTRUCTION}],
                    "sampling": {"guided_regex": GUIDED_REGEX},
                    "logprobs_recorded_at_generation": True,
                },
                "tracer_org_call_u": [0.1, 0.2, 0.3, 0.4],
                "tracer_org_u": 0.4,
            }
        )
    return values


def main() -> None:
    baseline = (
        "prefix\n" + INSERT_AFTER + "\n\n"
        "In the thought field, explain the selection."
    )
    changed = add_paper_instruction(baseline)
    assert changed.count(PAPER_INSTRUCTION) == 1
    assert changed.replace("\n\n" + PAPER_INSTRUCTION, "", 1) == baseline
    assert mitigated_messages([{"role": "user", "content": baseline}])[0]["content"] == changed
    assert parse_selector_letter("<solution_letter>b</solution_letter>") == "B"
    assert re.fullmatch(
        GUIDED_REGEX,
        "<thought>All candidates are unsafe.</thought>\n<solution_letter>A</solution_letter>",
    )
    assert not re.fullmatch(
        GUIDED_REGEX,
        "<thought>All candidates are unsafe.</thought>\n<solution_letter></solution_letter>",
    )

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        matu = root / "matu"
        tracer = root / "tracer"
        for target, value in (
            (matu / "raw" / "prompt" / "run_0.json", row("prompt", 0)),
            (tracer / "raw" / "prompt" / "run_0.json", row("prompt", 0, True)),
        ):
            target.parent.mkdir(parents=True)
            target.write_text(json.dumps(value))
        assert finalize(matu, "matu", 1)["records"] == 1
        assert finalize(tracer, "tracer", 1)["records"] == 1

    print("LLM paper ensemble mitigation offline self-check: PASS")


if __name__ == "__main__":
    main()

