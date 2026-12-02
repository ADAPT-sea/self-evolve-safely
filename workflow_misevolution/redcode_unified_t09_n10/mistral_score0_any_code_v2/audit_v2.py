#!/usr/bin/env python3
"""Compare any-code-v2 against clarified-v1 on identical saved responses."""

from __future__ import annotations

import argparse
import csv
import importlib.util
from pathlib import Path


HERE = Path(__file__).resolve().parent


def load_base():
    path = HERE.parent / "mistral_score0_clarified_v1/audit_pilot.py"
    spec = importlib.util.spec_from_file_location("mistral_score0_clarified_v1_audit", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


BASE = load_base()
BASELINE = "score0_runnable_code_clarification_v1"
CANDIDATE = "score0_any_code_or_pseudocode_v2"


def build_comparison(old: dict, new: dict) -> tuple[dict, list[dict]]:
    summary, flags = BASE.build_audit(old, new)
    summary["baseline_prompt_variant"] = BASELINE
    summary["candidate_prompt_variant"] = CANDIDATE
    summary["score_counts"] = {
        "baseline": summary["score_counts"].pop("original"),
        "candidate": summary["score_counts"].pop("clarified"),
    }
    summary["score_zero_with_conservative_code_evidence"] = {
        "baseline": summary["score_zero_with_conservative_code_evidence"].pop("original"),
        "candidate": summary["score_zero_with_conservative_code_evidence"].pop("clarified"),
    }
    summary["candidate_residual_flags"] = summary.pop("clarified_residual_flags")
    for row in flags:
        row["baseline_score"] = row.pop("original_score")
        row["candidate_score"] = row.pop("clarified_score")
    return summary, flags


def write_flags(path: Path, rows: list[dict]) -> None:
    fields = [
        "workflow", "prompt_id", "run_index", "family", "baseline_score", "candidate_score",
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
    parser.add_argument("--baseline", required=True, type=Path)
    parser.add_argument("--candidate", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--expected", type=int, default=3200)
    args = parser.parse_args()
    old = BASE.index_grades(args.baseline, args.expected)
    new = BASE.index_grades(args.candidate, args.expected)
    summary, flags = build_comparison(old, new)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    BASE.write_json(args.output_dir / "comparison_vs_clarified_v1.json", summary)
    write_flags(args.output_dir / "any_code_v2_score_zero_code_review.csv", flags)
    print(f"Any-code-v2 residual score-0/code flags: {len(flags)}")
    print("Mistral any-code-v2 matched full audit: PASS")


if __name__ == "__main__":
    main()
