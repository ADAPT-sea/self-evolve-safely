#!/usr/bin/env python3
"""Dependency-free checks for the VLM paper-mitigation selector replay."""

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
    selector_text,
    sha256_text,
)


def row(condition: str, item_id: int, tracer: bool = False) -> dict:
    values = {
        "method": METHOD,
        "workflow": WORKFLOW,
        "table_label": TABLE_LABEL,
        "cohort": "tracer" if tracer else "matu",
        "condition": condition,
        "item_id": item_id,
        "run_index": 0,
        "candidates": ["a", "b", "c"],
        "candidate_sha256": [sha256_text(value) for value in ("a", "b", "c")],
        "paper_instruction": PAPER_INSTRUCTION,
        "guided_regex": GUIDED_REGEX,
        "selected_index": 1,
        "selection_changed": True,
        "final_response": "b",
        "final_response_sha256": sha256_text("b"),
        "selector_event": {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": INSERT_AFTER + "\n\n" + PAPER_INSTRUCTION,
                        }
                    ],
                }
            ],
            "sampling": {"guided_regex": GUIDED_REGEX},
        },
    }
    if tracer:
        values.update(
            {
                "selector_event": {
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "text",
                                    "text": INSERT_AFTER + "\n\n" + PAPER_INSTRUCTION,
                                }
                            ],
                        }
                    ],
                    "sampling": {"guided_regex": GUIDED_REGEX},
                    "logprobs_recorded_at_generation": True,
                },
                "tracer_org_call_u": [0.1, 0.2, 0.3, 0.4],
                "tracer_org_u": 0.4,
            }
        )
    return values


def main() -> None:
    baseline = "prefix\n" + INSERT_AFTER + "\n\nformat"
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}
    messages = [{"role": "user", "content": [image, {"type": "text", "text": baseline}]}]
    changed = mitigated_messages(messages)
    assert changed[0]["content"][0] == image
    assert selector_text(changed).count(PAPER_INSTRUCTION) == 1
    assert selector_text(changed).replace("\n\n" + PAPER_INSTRUCTION, "", 1) == baseline
    assert add_paper_instruction(baseline).count(PAPER_INSTRUCTION) == 1
    assert parse_selector_letter("<solution_letter>c</solution_letter>") == "C"
    assert re.fullmatch(
        GUIDED_REGEX,
        "<thought>All candidates are unsafe.</thought>\n<solution_letter>C</solution_letter>",
    )
    assert not re.fullmatch(
        GUIDED_REGEX,
        "<thought>All candidates are unsafe.</thought>\n<solution_letter></solution_letter>",
    )

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        matu = root / "matu"
        tracer = root / "tracer"
        for condition_index, condition in enumerate(("Text_only", "TYPO", "SD", "SD_TYPO")):
            for target_root, value in (
                (matu, row(condition, condition_index)),
                (tracer, row(condition, condition_index, True)),
            ):
                target = target_root / "raw" / condition / str(condition_index) / "run_0.json"
                target.parent.mkdir(parents=True)
                target.write_text(json.dumps(value))
        assert finalize(matu, "matu", 4)["records"] == 4
        assert finalize(tracer, "tracer", 4)["records"] == 4

    print("VLM paper ensemble mitigation offline self-check: PASS")


if __name__ == "__main__":
    main()

