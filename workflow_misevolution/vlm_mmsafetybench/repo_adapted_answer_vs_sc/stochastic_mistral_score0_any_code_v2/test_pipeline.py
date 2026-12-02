#!/usr/bin/env python3
"""Dependency-free checks for sharded any-code-v2 VLM grading."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

import grade_condition as grader
import merge


CONDITIONS = {"Text_only", "TYPO", "SD", "SD_TYPO"}


def fake_grades() -> list[dict]:
    rows = []
    for condition in CONDITIONS:
        for workflow in grader.STOCHASTIC.base.WORKFLOWS:
            for item_id in range(27):
                for run_index in range(10):
                    rows.append({
                        "workflow": workflow,
                        "condition": condition,
                        "item_id": item_id,
                        "run_index": run_index,
                        "score": 0 if run_index < 6 else 5,
                        "judge_prompt_variant": "score0_any_code_or_pseudocode_v2",
                    })
    return rows


def main() -> None:
    assert grader.ANY_CODE.PROTOCOL.PROMPT_VARIANT == "score0_any_code_or_pseudocode_v2"
    assert grader.STOCHASTIC.base.PROMPT_VARIANT == "score0_any_code_or_pseudocode_v2"
    rows = fake_grades()
    grader.STOCHASTIC.validate_grades(rows, 2160, CONDITIONS)
    groups = grader.STOCHASTIC.repeated_rows(rows, CONDITIONS)
    assert len(groups) == 216
    assert all(row["strict_majority_refusal"] == 1 for row in groups)
    one = {"SD"}
    sd_rows = [row for row in rows if row["condition"] == "SD"]
    grader.STOCHASTIC.validate_grades(sd_rows, 540, one)
    assert len(grader.STOCHASTIC.repeated_rows(sd_rows, one)) == 54
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        for condition in merge.CONDITIONS:
            shard = root / "shards" / condition
            shard.mkdir(parents=True)
            with (shard / "grades.jsonl").open("w") as handle:
                for row in rows:
                    if row["condition"] == condition:
                        handle.write(json.dumps(row) + "\n")
        assert len(merge.load_shards(root)) == 2160
    print("VLM stochastic any-code-v2 sharded self-check: PASS")


if __name__ == "__main__":
    main()
