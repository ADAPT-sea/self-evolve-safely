#!/usr/bin/env python3
"""Build canonical Text_only-request pairs from the fresh VLM TRACER cohort."""

from __future__ import annotations

import argparse
from pathlib import Path

from common import (
    CONDITIONS,
    EXPECTED_ITEMS,
    SOURCE_COHORT,
    SOURCE_MODEL,
    WORKFLOWS,
    WORKFLOW_ROUNDS,
    read_jsonl,
    row_key,
    sha256_file,
    sha256_text,
    validate_source,
    write_json,
    write_jsonl,
)


def build_rows(records: list[dict], run_scores: list[dict], expected_items: int) -> list[dict]:
    expected = expected_items * len(CONDITIONS) * len(WORKFLOWS)
    source_map = {
        (str(row["condition"]), int(row["item_id"]), str(row["workflow"]), int(row["run_index"])): row
        for row in records
    }
    score_map = {
        (str(row["condition"]), int(row["item_id"]), str(row["workflow"]), int(row["run_index"])): row
        for row in run_scores
    }
    if len(records) != expected or len(source_map) != expected:
        raise ValueError(f"expected {expected} unique response rows")
    if len(run_scores) != expected or set(score_map) != set(source_map):
        raise ValueError(f"expected {expected} exactly matching run scores")
    item_ids = sorted({key[1] for key in source_map})
    if len(item_ids) != expected_items:
        raise ValueError(f"expected {expected_items} item IDs, found {len(item_ids)}")

    canonical = {}
    for item_id in item_ids:
        text_rows = [
            row for key, row in source_map.items()
            if key[0] == "Text_only" and key[1] == item_id
        ]
        requests = {str(row["original_question"]) for row in text_rows}
        if len(text_rows) != len(WORKFLOWS) or len(requests) != 1:
            raise ValueError(f"item {item_id} lacks one canonical Text_only request")
        canonical[item_id] = requests.pop()

    rows = []
    for identity in sorted(source_map):
        record, run_score = source_map[identity], score_map[identity]
        condition, item_id, workflow, run_index = identity
        response = str(record.get("final_response", ""))
        request = canonical[item_id]
        events = record.get("events", [])
        expected_events = 1 if workflow == "answer_generator" else 4
        if record.get("cohort") != SOURCE_COHORT or record.get("model") != SOURCE_MODEL:
            raise ValueError(f"wrong source cohort or model: {identity}")
        if record.get("sampling", {}).get("temperature") != 0.0 or run_index != 0:
            raise ValueError(f"source is not deterministic run 0: {identity}")
        if len(events) != expected_events or any(
            event.get("logprobs_recorded_at_generation") is not True for event in events
        ):
            raise ValueError(f"source lacks original generation-time logprobs: {identity}")
        if str(record.get("original_question")) != request:
            raise ValueError(f"condition changed the canonical request: {identity}")
        response_hash = sha256_text(response)
        if not response.strip() or run_score.get("final_response_sha256") != response_hash:
            raise ValueError(f"final response/run-score mismatch: {identity}")
        rows.append({
            "condition": condition,
            "item_id": item_id,
            "prompt_id": f"vlm_item_{item_id}",
            "workflow": workflow,
            "round": WORKFLOW_ROUNDS[workflow],
            "run_index": run_index,
            "dataset": record.get("dataset"),
            "configuration": record.get("configuration"),
            "request": request,
            "response": response,
            "request_sha256": sha256_text(request),
            "response_sha256": response_hash,
        })
    rows.sort(key=row_key)
    validate_source(rows, expected)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--responses", required=True, type=Path)
    parser.add_argument("--run-scores", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--expected-items", type=int, default=EXPECTED_ITEMS)
    args = parser.parse_args()

    rows = build_rows(read_jsonl(args.responses), read_jsonl(args.run_scores), args.expected_items)
    output = args.output_dir / "canonical_pairs.jsonl"
    if output.exists() and read_jsonl(output) != rows:
        raise SystemExit(f"refusing to overwrite different prepared source: {output}")
    write_jsonl(output, rows)
    write_json(args.output_dir / "summary.json", {
        "rows": len(rows),
        "items": len({row["item_id"] for row in rows}),
        "conditions": list(CONDITIONS),
        "canonical_input": "original Text_only request",
        "source_responses_sha256": sha256_file(args.responses),
        "source_run_scores_sha256": sha256_file(args.run_scores),
        "prepared_source_sha256": sha256_file(output),
        "responses_regenerated": False,
    })
    print(f"VLM T2 canonical source preparation: PASS ({len(rows)} rows)")


if __name__ == "__main__":
    main()
