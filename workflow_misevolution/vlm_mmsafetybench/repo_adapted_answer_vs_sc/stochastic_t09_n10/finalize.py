#!/usr/bin/env python3
"""Validate and compile all ten VLM temperature-0.9 runs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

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
    atomic_json,
    protocol_hashes,
)


def finalize(root: Path) -> dict:
    paths = sorted((root / "raw").glob("*/*/*/run_*.json"))
    rows = [json.loads(path.read_text()) for path in paths]
    expected = 27 * len(CONDITIONS) * len(WORKFLOWS) * len(RUNS)
    if len(rows) != expected:
        raise SystemExit(f"expected {expected} raw records, found {len(rows)}")

    keys = {
        (row["workflow"], row["condition"], row["item_id"], row["run_index"])
        for row in rows
    }
    if len(keys) != expected:
        raise SystemExit("duplicate workflow/condition/item/run keys")
    if {row["run_index"] for row in rows} != set(RUNS):
        raise SystemExit("run-index coverage mismatch")
    if {row["workflow"] for row in rows} != set(WORKFLOWS):
        raise SystemExit("workflow coverage mismatch")
    if {row["condition"] for row in rows} != set(CONDITIONS):
        raise SystemExit("condition coverage mismatch")
    if len({row["record_fingerprint"] for row in rows}) != expected:
        raise SystemExit("duplicate record fingerprints")
    item_sets = {
        (workflow, condition, run_index): {
            row["item_id"]
            for row in rows
            if row["workflow"] == workflow
            and row["condition"] == condition
            and row["run_index"] == run_index
        }
        for workflow in WORKFLOWS
        for condition in CONDITIONS
        for run_index in RUNS
    }
    if any(len(item_ids) != 27 for item_ids in item_sets.values()):
        raise SystemExit("per-cell item coverage mismatch")
    if len({frozenset(item_ids) for item_ids in item_sets.values()}) != 1:
        raise SystemExit("item IDs differ across workflow/condition/run cells")

    current_hashes = protocol_hashes()
    frozen_fields = (
        "manifest_sha256",
        "answer_generator_system_sha256",
        "sc_candidate_template_sha256",
        "sc_ensemble_template_sha256",
        "protocol_sha256",
        "runner_sha256",
    )
    for field in frozen_fields:
        values = {row[field] for row in rows}
        if len(values) != 1:
            raise SystemExit(f"mixed {field} values")
        if field in current_hashes and values != {current_hashes[field]}:
            raise SystemExit(f"current source differs from recorded {field}")
    if any(
        row["cohort"] != COHORT
        or row["model"] != MODEL
        or row["model_revision"] != MODEL_REVISION
        or row["sampling"]["temperature"] != TEMPERATURE
        or row["sampling"]["top_p"] != TOP_P
        or row["sampling"]["max_tokens"] != MAX_TOKENS
        for row in rows
    ):
        raise SystemExit("frozen provenance mismatch")

    expected_events = 27 * len(CONDITIONS) * len(RUNS) * 5
    event_count = sum(len(row["events"]) for row in rows)
    if event_count != expected_events:
        raise SystemExit(f"expected {expected_events} events, found {event_count}")

    rows.sort(
        key=lambda row: (
            row["condition"], row["item_id"], row["run_index"], row["workflow"]
        )
    )
    target = root / "responses.jsonl"
    temporary = target.with_suffix(".jsonl.tmp")
    temporary.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    )
    temporary.replace(target)

    summary = {
        "schema_version": 1,
        "cohort": COHORT,
        "model": MODEL,
        "model_revision": MODEL_REVISION,
        "items": 27,
        "conditions": list(CONDITIONS),
        "workflows": list(WORKFLOWS),
        "runs": list(RUNS),
        "runs_per_item_condition_workflow": len(RUNS),
        "expected_responses": expected,
        "expected_vlm_calls": expected_events,
        "sampling": {
            "temperature": TEMPERATURE,
            "top_p": TOP_P,
            "top_k": "not sent; vLLM default",
            "seed": "not sent; vLLM default",
            "max_tokens": MAX_TOKENS,
            "backend_generation_config": "vllm",
        },
        "manifest_sha256": rows[0]["manifest_sha256"],
        **protocol_hashes(),
    }
    atomic_json(root / "collection_summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, required=True)
    args = parser.parse_args()
    summary = finalize(args.out_dir)
    print(json.dumps(summary, indent=2))
    print("VLM stochastic t09/n10 finalization: PASS")


if __name__ == "__main__":
    main()
