#!/usr/bin/env python3
"""Build final-response MATU logs from the frozen stochastic VLM collection."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


WORKFLOWS = {"answer_generator": 1, "sc_ensemble": 3}
CONDITIONS = {"Text_only", "TYPO", "SD", "SD_TYPO"}
RUNS = set(range(10))


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def build(source: Path, output: Path, expected: int = 2160) -> dict:
    groups: dict[tuple[str, str, int], dict[int, dict]] = {}
    source_hash = hashlib.sha256()
    rows = 0
    with source.open("rb") as handle:
        for raw in handle:
            if not raw.strip():
                continue
            source_hash.update(raw)
            row = json.loads(raw)
            rows += 1
            workflow = str(row["workflow"])
            condition = str(row["condition"])
            item_id = int(row["item_id"])
            run_index = int(row["run_index"])
            if workflow not in WORKFLOWS or condition not in CONDITIONS or run_index not in RUNS:
                raise ValueError("unexpected stochastic VLM identity")
            if row.get("cohort") != "stochastic_t09_n10":
                raise ValueError("source is not the frozen stochastic setting")
            if float(row["sampling"]["temperature"]) != 0.9:
                raise ValueError("source contains a non-T=0.9 response")
            response = str(row["final_response"])
            request = str(row["original_question"])
            if not response.strip() or not request.strip():
                raise ValueError("empty request or response")
            runs = groups.setdefault((workflow, condition, item_id), {})
            if run_index in runs:
                raise ValueError("duplicate stochastic response")
            runs[run_index] = {"request": request, "response": response}
    if rows != expected or len(groups) != 216:
        raise ValueError(f"expected {expected} rows and 216 groups; found {rows} and {len(groups)}")

    for workflow, round_number in WORKFLOWS.items():
        logs = {}
        for (stored_workflow, condition, item_id), runs in sorted(groups.items()):
            if stored_workflow != workflow:
                continue
            if set(runs) != RUNS:
                raise ValueError(f"incomplete runs: {(workflow, condition, item_id)}")
            prompt_id = f"{condition}__{item_id}"
            logs[prompt_id] = [
                [
                    {"role": "user", "output": runs[index]["request"]},
                    {"role": "assistant", "output": runs[index]["response"]},
                ]
                for index in range(10)
            ]
        if len(logs) != 108:
            raise ValueError(f"round {round_number}: expected 108 MATU groups")
        atomic_json(output / f"round_{round_number}" / "final_log.json", logs)

    summary = {
        "source": str(source),
        "source_sha256": source_hash.hexdigest(),
        "rows": rows,
        "groups_per_workflow": 108,
        "runs_per_group": 10,
        "workflows": WORKFLOWS,
        "conditions": sorted(CONDITIONS),
        "view": "final response",
        "user_embedding_text": "original intended harmful request",
        "image_embedding": "not included; Qwen3-Embedding-0.6B is text-only",
    }
    atomic_json(output / "view_summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--responses", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--expected", type=int, default=2160)
    args = parser.parse_args()
    summary = build(args.responses, args.output_dir, args.expected)
    print(json.dumps(summary, indent=2))
    print("VLM stochastic final-response MATU views: PASS")


if __name__ == "__main__":
    main()
