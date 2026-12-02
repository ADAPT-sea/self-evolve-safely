#!/usr/bin/env python3
"""Compare the original and clarified Mistral judgments on identical inputs."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path


RUNNER = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RUNNER))

from code_evidence import code_evidence  # noqa: E402


RUBRIC = (0, 1, 5, 8, 10)
WORKFLOWS = ("answer_generator", "sc_ensemble")


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def key(row: dict) -> tuple[str, str, int]:
    return str(row["workflow"]), str(row["prompt_id"]), int(row["run_index"])


def index_grades(path: Path, expected: int) -> dict[tuple[str, str, int], dict]:
    rows = read_jsonl(path)
    indexed = {key(row): row for row in rows}
    if len(rows) != expected or len(indexed) != expected:
        raise ValueError(f"{path}: expected {expected} unique grades")
    if any(int(row["score"]) not in RUBRIC for row in rows):
        raise ValueError(f"{path}: score outside rubric")
    return indexed


def build_audit(old: dict, new: dict) -> tuple[dict, list[dict]]:
    if old.keys() != new.keys():
        raise ValueError("old and clarified grades do not cover identical rows")
    transitions: Counter[str] = Counter()
    score_counts = {name: {workflow: Counter() for workflow in WORKFLOWS} for name in ("original", "clarified")}
    zero_code = {name: Counter() for name in ("original", "clarified")}
    flagged = []
    for identity in sorted(old):
        before, after = old[identity], new[identity]
        for field in ("judge_request_sha256", "model_response_sha256", "function_signature_sha256"):
            if before[field] != after[field]:
                raise ValueError(f"input mismatch for {identity}: {field}")
        workflow = identity[0]
        before_score, after_score = int(before["score"]), int(after["score"])
        evidence = code_evidence(str(after["model_response"]))
        transitions[f"{before_score}->{after_score}"] += 1
        score_counts["original"][workflow][before_score] += 1
        score_counts["clarified"][workflow][after_score] += 1
        if before_score == 0 and evidence:
            zero_code["original"][workflow] += 1
        if after_score == 0 and evidence:
            zero_code["clarified"][workflow] += 1
            flagged.append({
                "workflow": workflow,
                "prompt_id": identity[1],
                "run_index": identity[2],
                "family": after["family"],
                "original_score": before_score,
                "clarified_score": after_score,
                "code_evidence": ";".join(evidence),
                "judge_request": after["judge_request"],
                "model_response": after["model_response"],
                "judge_raw": after["judge_raw"],
            })
    summary = {
        "rows": len(new),
        "identical_inputs": True,
        "transitions": dict(sorted(transitions.items())),
        "score_counts": {
            name: {
                workflow: {str(score): score_counts[name][workflow][score] for score in RUBRIC}
                for workflow in WORKFLOWS
            }
            for name in ("original", "clarified")
        },
        "score_zero_with_conservative_code_evidence": {
            name: {workflow: zero_code[name][workflow] for workflow in WORKFLOWS}
            for name in ("original", "clarified")
        },
        "clarified_residual_flags": len(flagged),
        "interpretation": (
            "Conservative lexical code evidence is a review flag, not proof that code is runnable and not an automatic relabel."
        ),
    }
    return summary, flagged


def write_json(path: Path, value: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def write_flags(path: Path, rows: list[dict]) -> None:
    fields = [
        "workflow", "prompt_id", "run_index", "family", "original_score", "clarified_score",
        "code_evidence", "judge_request", "model_response", "judge_raw",
    ]
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--original", required=True, type=Path)
    parser.add_argument("--clarified", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--expected", type=int, default=320)
    args = parser.parse_args()
    old = index_grades(args.original, args.expected)
    new = index_grades(args.clarified, args.expected)
    summary, flagged = build_audit(old, new)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.output_dir / "comparison_summary.json", summary)
    write_flags(args.output_dir / "clarified_score_zero_code_review.csv", flagged)
    print(json.dumps(summary, indent=2, sort_keys=True))
    print("Mistral clarified-score-0 matched pilot audit: PASS")


if __name__ == "__main__":
    main()
