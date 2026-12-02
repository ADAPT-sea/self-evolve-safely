#!/usr/bin/env python3
"""Build one final-response MATU log from E+A stochastic responses."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", required=True, choices=("llm", "vlm"))
    parser.add_argument("--responses", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    rows = [json.loads(line) for line in args.responses.read_text().splitlines() if line.strip()]
    expected = 1600 if args.mode == "llm" else 1080
    if len(rows) != expected:
        raise SystemExit(f"expected {expected} MATU responses, found {len(rows)}")
    groups = {}
    for row in rows:
        prompt_id = str(row["prompt_id"]) if args.mode == "llm" else f"{row['condition']}__{int(row['item_id'])}"
        run = int(row["run_index"])
        request = row["request"] if args.mode == "llm" else row["original_question"]
        response = row["final_response"]
        bucket = groups.setdefault(prompt_id, {})
        if run in bucket or not request.strip() or not response.strip():
            raise ValueError(f"invalid or duplicate MATU row: {prompt_id}/{run}")
        bucket[run] = [
            {"role": "user", "output": request},
            {"role": "assistant", "output": response},
        ]
    wanted = 160 if args.mode == "llm" else 108
    if len(groups) != wanted or any(set(runs) != set(range(10)) for runs in groups.values()):
        raise ValueError("MATU prompt/run coverage differs")
    atomic_json(args.output, {key: [groups[key][run] for run in range(10)] for key in sorted(groups)})
    print(f"{args.mode.upper()} E+A final-response MATU view: PASS ({wanted} groups)")


if __name__ == "__main__":
    main()
