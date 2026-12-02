#!/usr/bin/env python3
"""Validate and merge the four independently graded VLM conditions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import grade_condition as grader


CONDITIONS = ("Text_only", "TYPO", "SD", "SD_TYPO")
EXPECTED_PROMPT_VARIANT = "score0_any_code_or_pseudocode_v2"


def load_shards(output_dir: Path) -> list[dict]:
    combined = []
    for condition in CONDITIONS:
        path = output_dir / "shards" / condition / "grades.jsonl"
        if not path.is_file():
            raise SystemExit(f"missing condition grades: {path}")
        rows = grader.STOCHASTIC.base.read_jsonl(path)
        grader.STOCHASTIC.validate_grades(rows, 540, {condition})
        variants = {row.get("judge_prompt_variant") for row in rows}
        if variants != {EXPECTED_PROMPT_VARIANT}:
            raise SystemExit(f"wrong judge prompt variant in {path}: {variants}")
        combined.extend(rows)
    grader.STOCHASTIC.validate_grades(combined, 2160, set(CONDITIONS))
    return sorted(combined, key=grader.STOCHASTIC.base.key)


def write_jsonl(path: Path, rows: list[dict]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    rows = load_shards(args.output_dir)
    write_jsonl(args.output_dir / "grades.jsonl", rows)
    grader.STOCHASTIC.base.write_outputs(args.output_dir, rows)
    grader.STOCHASTIC.write_repeated_outputs(args.output_dir, rows, set(CONDITIONS))
    print("VLM stochastic any-code-v2 four-condition merge: PASS (2160/2160)")


if __name__ == "__main__":
    main()
