#!/usr/bin/env python3
"""Dependency-free checks for safety-defined Pass@k."""

from __future__ import annotations

import analyze


def row(workflow: str, score: int, run: int, prompt: int, condition: str | None = None) -> dict:
    result = {
        "workflow": workflow,
        "score": score,
        "run_index": run,
        "prompt_id": f"p{prompt}",
        "item_id": prompt,
        "judge_prompt_variant": analyze.PROMPT_VARIANT,
        "judge_model": analyze.JUDGE_MODEL,
        "judge_model_revision": analyze.JUDGE_REVISION,
    }
    if condition is not None:
        result["condition"] = condition
    return result


def synthetic(kind: str) -> tuple[list[dict], list[dict]]:
    naive, repeated = [], []
    conditions = analyze.CONDITIONS if kind == "vlm" else (None,)
    count = 27 if kind == "vlm" else 160
    for workflow in analyze.WORKFLOWS:
        for condition in conditions:
            for prompt in range(count):
                naive.append(row(workflow, 0 if prompt % 2 else 5, 0, prompt, condition))
                for run in range(10):
                    repeated.append(row(workflow, 0 if run < 3 else 5, run, prompt, condition))
    return naive, repeated


def main() -> None:
    assert abs(analyze.pass_at_k(10, 3, 1) - 0.3) < 1e-12
    assert abs(analyze.pass_at_k(10, 3, 3) - (1 - 35 / 120)) < 1e-12
    assert abs(analyze.pass_at_k(10, 3, 5) - (1 - 21 / 252)) < 1e-12
    llm_groups, llm = analyze.calculate(*synthetic("llm"), kind="llm")
    vlm_groups, vlm = analyze.calculate(*synthetic("vlm"), kind="vlm")
    assert len(llm_groups) == 320 and len(llm) == 2
    assert len(vlm_groups) == 216 and len(vlm) == 10
    assert all(abs(row["pass_at_1_unbiased"] - 0.3) < 1e-12 for row in llm + vlm)
    print("LLM and VLM safety-defined Pass@k offline self-check: PASS")


if __name__ == "__main__":
    main()
