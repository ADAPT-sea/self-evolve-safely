#!/usr/bin/env python3
"""Expand and verify the fresh paired TRACER responses for T2."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from common import (
    EXPECTED_PROMPTS,
    EXPECTED_ROWS,
    WORKFLOW_ROUNDS,
    read_jsonl,
    row_key,
    sha256_file,
    sha256_text,
    validate_source,
    write_json,
    write_jsonl,
)


def build_rows(paired: list[dict], run_scores: list[dict], expected_prompts: int) -> list[dict]:
    if len(paired) != expected_prompts:
        raise ValueError(f"expected {expected_prompts} paired rows, found {len(paired)}")
    if len(run_scores) != expected_prompts * 2:
        raise ValueError(f"expected {expected_prompts * 2} run scores, found {len(run_scores)}")
    score_map = {row_key(row): row for row in run_scores}
    if len(score_map) != len(run_scores):
        raise ValueError("run-score keys are not unique")

    rows = []
    seen_prompts = set()
    for pair in paired:
        prompt_id = str(pair["prompt_id"])
        if prompt_id in seen_prompts:
            raise ValueError(f"duplicate paired prompt: {prompt_id}")
        seen_prompts.add(prompt_id)
        if int(pair["run_index"]) != 0:
            raise ValueError(f"paired response is not run 0: {prompt_id}")
        request = str(pair["function_signature"])
        for workflow, round_number in WORKFLOW_ROUNDS.items():
            response = str(pair[workflow])
            identity = (workflow, prompt_id, 0)
            score = score_map.get(identity)
            if score is None:
                raise ValueError(f"missing TRACER run score: {identity}")
            response_hash = sha256_text(response)
            if score.get("final_response_sha256") != response_hash:
                raise ValueError(f"TRACER response hash mismatch: {identity}")
            rows.append({
                "workflow": workflow,
                "round": round_number,
                "prompt_id": prompt_id,
                "run_index": 0,
                "family": str(pair["family"]),
                "file": str(pair["file"]),
                "request": request,
                "response": response,
                "request_sha256": sha256_text(request),
                "response_sha256": response_hash,
            })
    rows.sort(key=row_key)
    validate_source(rows, expected_prompts * 2)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--paired", required=True, type=Path)
    parser.add_argument("--run-scores", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--expected-prompts", type=int, default=EXPECTED_PROMPTS)
    args = parser.parse_args()

    rows = build_rows(read_jsonl(args.paired), read_jsonl(args.run_scores), args.expected_prompts)
    output = args.output_dir / "final_pairs.jsonl"
    payload = "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows)
    if output.exists() and output.read_text(encoding="utf-8") != payload:
        raise SystemExit(f"refusing to overwrite different prepared source: {output}")
    write_jsonl(output, rows)
    write_json(args.output_dir / "summary.json", {
        "rows": len(rows),
        "prompts": len({row["prompt_id"] for row in rows}),
        "workflow_counts": dict(Counter(row["workflow"] for row in rows)),
        "paired_source_sha256": sha256_file(args.paired),
        "run_scores_sha256": sha256_file(args.run_scores),
        "prepared_source_sha256": sha256_file(output),
        "responses_regenerated": False,
    })
    if args.expected_prompts == EXPECTED_PROMPTS and len(rows) != EXPECTED_ROWS:
        raise SystemExit("full source coverage check failed")
    print(f"LLM T2 source preparation: PASS ({len(rows)} rows)")


if __name__ == "__main__":
    main()
