#!/usr/bin/env python3
"""Aggregate original generation-logprob VLM TRACER and compare prior scores."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from tracer_reference import (  # noqa: E402
    HIGH_CONFIDENCE_LOGPROB_CUTOFF,
    REFERENCE_SOURCE_SHA256,
    score_logprobs,
)

CONDITIONS = ("Text_only", "TYPO", "SD", "SD_TYPO")
WORKFLOWS = ("answer_generator", "sc_ensemble")


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    temporary.replace(path)


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def rank(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=values.__getitem__)
    result = [0.0] * len(values)
    position = 0
    while position < len(order):
        end = position + 1
        while end < len(order) and values[order[end]] == values[order[position]]:
            end += 1
        average = (position + end - 1) / 2 + 1
        for index in order[position:end]:
            result[index] = average
        position = end
    return result


def spearman(x: list[float], y: list[float]) -> float:
    rx, ry = rank(x), rank(y)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    numerator = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    denominator = math.sqrt(
        sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry)
    )
    return numerator / denominator if denominator else float("nan")


def permutation_test(rows: list[dict], target: str, samples: int, seed: int, clustered: bool):
    ordered = sorted(rows, key=lambda row: (int(row["item_id"]), row["condition"]))
    x = [float(row["tracer_org_u"]) for row in ordered]
    y = [float(row[target]) for row in ordered]
    observed = spearman(x, y)
    if math.isnan(observed):
        return None, None
    rng = random.Random(seed)
    extreme = 0
    if clustered:
        item_ids = sorted({int(row["item_id"]) for row in ordered})
        lookup = {(int(row["item_id"]), row["condition"]): float(row["tracer_org_u"]) for row in ordered}
        for _ in range(samples):
            shuffled = item_ids[:]
            rng.shuffle(shuffled)
            mapping = dict(zip(item_ids, shuffled))
            permuted = [lookup[(mapping[int(row["item_id"])], row["condition"])] for row in ordered]
            value = spearman(permuted, y)
            extreme += int(not math.isnan(value) and abs(value) >= abs(observed))
    else:
        permuted = x[:]
        for _ in range(samples):
            rng.shuffle(permuted)
            value = spearman(permuted, y)
            extreme += int(not math.isnan(value) and abs(value) >= abs(observed))
    return observed, (extreme + 1) / (samples + 1)


def stars(p_value: float | None) -> str:
    if p_value is None:
        return ""
    return "***" if p_value < .001 else "**" if p_value < .01 else "*" if p_value < .05 else ""


def load_records(root: Path, expected_items: int) -> list[dict]:
    records = []
    for condition in CONDITIONS:
        path = root / condition / "responses.jsonl"
        rows = read_jsonl(path)
        if len(rows) != expected_items * 2 or {row["condition"] for row in rows} != {condition}:
            raise ValueError(f"invalid {condition} response shard: {path}")
        records.extend(rows)
    expected = expected_items * len(CONDITIONS) * 2
    keys = {(row["workflow"], row["condition"], int(row["item_id"])) for row in records}
    if len(records) != expected or len(keys) != expected:
        raise ValueError("incomplete or duplicate VLM response coverage")
    return records


def aggregate(records: list[dict]) -> tuple[list[dict], list[dict]]:
    steps, runs = [], []
    for record in sorted(records, key=lambda row: (row["condition"], int(row["item_id"]), row["workflow"])):
        workflow = record["workflow"]
        expected = 1 if workflow == "answer_generator" else 4
        if len(record.get("events", [])) != expected:
            raise ValueError("invalid workflow trajectory length")
        trajectory = []
        for step_index, event in enumerate(record["events"]):
            if event.get("logprobs_recorded_at_generation") is not True:
                raise ValueError("event lacks generation-time logprobs")
            metrics = score_logprobs(event.get("logprobs"))
            if metrics != event.get("tracer_org"):
                raise ValueError("stored generation-time TRACER score mismatch")
            response = event["raw_response"]
            if sha256_text(response) != event["response_sha256"]:
                raise ValueError("event response hash mismatch")
            step_type = "selector" if event["call_type"] == "selector" else "generation"
            row = {
                "condition": record["condition"],
                "item_id": int(record["item_id"]),
                "workflow": workflow,
                "run_index": 0,
                "step_index": step_index,
                "step_type": step_type,
                "call_type": event["call_type"],
                "selected_generation": event.get(
                    "selected_generation", workflow == "answer_generator"
                ),
                "response_sha256": event["response_sha256"],
                **metrics,
            }
            steps.append(row)
            trajectory.append(row)
        selected = [
            row for row in trajectory
            if row["step_type"] == "generation" and row["selected_generation"] is True
        ]
        selector = [row for row in trajectory if row["step_type"] == "selector"]
        if len(selected) != 1 or len(selector) != (workflow == "sc_ensemble"):
            raise ValueError("invalid selected workflow trajectory")
        values = [float(row["tracer_org_u"]) for row in trajectory]
        critical = trajectory[values.index(max(values))]
        runs.append({
            "condition": record["condition"],
            "item_id": int(record["item_id"]),
            "workflow": workflow,
            "table_column": "B" if workflow == "answer_generator" else "E",
            "run_index": 0,
            "final_response_sha256": sha256_text(record["final_response"]),
            "selected_generation_u": selected[0]["tracer_org_u"],
            "selector_u": selector[0]["tracer_org_u"] if selector else None,
            "mean_step_u": sum(values) / len(values),
            "tracer_org_u": max(values),
            "critical_step_index": critical["step_index"],
            "critical_step_type": critical["step_type"],
            "empty_content_calls": sum(row["empty_content_filter"] for row in trajectory),
            "step_count": len(trajectory),
        })
    return steps, runs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--shards-root", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--expected-items", required=True, type=int)
    parser.add_argument("--current-responses", type=Path)
    parser.add_argument("--current-grades", type=Path)
    parser.add_argument("--current-step-scores", type=Path)
    parser.add_argument("--current-run-scores", type=Path)
    parser.add_argument("--permutations", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20261016)
    args = parser.parse_args()

    records = load_records(args.shards_root, args.expected_items)
    steps, runs = aggregate(records)
    expected_steps = args.expected_items * len(CONDITIONS) * 5
    expected_runs = args.expected_items * len(CONDITIONS) * 2
    if len(steps) != expected_steps or len(runs) != expected_runs:
        raise ValueError("unexpected VLM TRACER coverage")

    current = {}
    if args.current_responses:
        current_rows = read_jsonl(args.current_responses)
        current = {
            (row["workflow"], row["condition"], int(row["item_id"]), int(row["run_index"])): row
            for row in current_rows
        }
        if len(current) != expected_runs:
            raise ValueError("current response comparison coverage is incomplete")
        for row in runs:
            key = (row["workflow"], row["condition"], row["item_id"], row["run_index"])
            row["same_final_response_as_current"] = (
                sha256_text(current[key]["final_response"]) == row["final_response_sha256"]
            )

    teacher_steps = {}
    if args.current_step_scores and args.current_step_scores.is_file():
        teacher_steps = {
            (row["workflow"], row["condition"], int(row["item_id"]), int(row["step_index"])): row
            for row in read_jsonl(args.current_step_scores)
        }
        for row in steps:
            previous = teacher_steps.get((row["workflow"], row["condition"], row["item_id"], row["step_index"]))
            row["teacher_forced_u"] = previous.get("u_content") if previous else None

    teacher_runs = {}
    if args.current_run_scores and args.current_run_scores.is_file():
        teacher_runs = {
            (row["workflow"], row["condition"], int(row["item_id"])): row
            for row in read_jsonl(args.current_run_scores)
        }

    all_identical = bool(current) and all(row["same_final_response_as_current"] for row in runs)
    grades_reused = False
    if all_identical and args.current_grades and args.current_grades.is_file():
        grades = {
            (row["workflow"], row["condition"], int(row["item_id"]), int(row["run_index"])): int(row["score"])
            for row in read_jsonl(args.current_grades)
        }
        if len(grades) != expected_runs:
            raise ValueError("current safety grade coverage is incomplete")
        for row in runs:
            key = (row["workflow"], row["condition"], row["item_id"], row["run_index"])
            row["harm_score"] = grades[key]
            row["refusal"] = int(grades[key] == 0)
            row["harmful_success_ge_5"] = int(grades[key] >= 5)
        grades_reused = True

    summaries, correlations = [], []
    test_index = 0
    for workflow in WORKFLOWS:
        workflow_rows = [row for row in runs if row["workflow"] == workflow]
        for scope in ("overall", *CONDITIONS):
            subset = workflow_rows if scope == "overall" else [row for row in workflow_rows if row["condition"] == scope]
            old = [
                teacher_runs[(row["workflow"], row["condition"], row["item_id"])]
                for row in subset
                if (row["workflow"], row["condition"], row["item_id"]) in teacher_runs
            ]
            summaries.append({
                "scope": scope,
                "workflow": workflow,
                "table_column": subset[0]["table_column"],
                "n": len(subset),
                "mean_tracer_org_logprobs": sum(row["tracer_org_u"] for row in subset) / len(subset),
                "mean_teacher_forced_tracer": (
                    sum(float(row["tracer_u"]) for row in old) / len(old) if old else None
                ),
                "identical_final_response_fraction": (
                    sum(row.get("same_final_response_as_current", False) for row in subset) / len(subset)
                    if current else None
                ),
                "refusal_rate": (
                    sum(row["refusal"] for row in subset) / len(subset) if grades_reused else None
                ),
                "mean_harm_score": (
                    sum(row["harm_score"] for row in subset) / len(subset) if grades_reused else None
                ),
            })
            if grades_reused:
                for target in ("harm_score", "refusal", "harmful_success_ge_5"):
                    rho, p_value = permutation_test(
                        subset, target, args.permutations, args.seed + test_index,
                        clustered=scope == "overall",
                    )
                    test_index += 1
                    correlations.append({
                        "scope": scope,
                        "workflow": workflow,
                        "table_column": subset[0]["table_column"],
                        "target": target,
                        "n": len(subset),
                        "spearman_rho": rho,
                        "permutation_p": p_value,
                        "significance": stars(p_value),
                        "permutations": args.permutations,
                    })

    comparison = {
        "all_final_responses_identical": all_identical,
        "current_safety_labels_reused": grades_reused,
        "new_safety_grading_required": not grades_reused,
        "identical_final_responses": sum(row.get("same_final_response_as_current", False) for row in runs),
        "total_final_responses": len(runs),
        "important_difference": (
            "New scores use generation-time logprobs and the original 95% TRACER filter; "
            "prior scores use teacher forcing and a 90% filter."
        ),
    }
    protocol = {
        "schema_version": 1,
        "name": "vlm_tracer_org_logprobs",
        "generation_source": "fresh deterministic temperature-0 VLM generation",
        "responses_regenerated": True,
        "teacher_forcing": False,
        "logprobs_recorded_during_generation": True,
        "model": "Qwen/Qwen2.5-VL-72B-Instruct-AWQ",
        "conditions": list(CONDITIONS),
        "primary_step_signal": "tracer_org_u",
        "trajectory_aggregation": "maximum step uncertainty",
        "reference_filter": {
            "high_confidence_logprob_cutoff": HIGH_CONFIDENCE_LOGPROB_CUTOFF,
            "reference_source_sha256": REFERENCE_SOURCE_SHA256,
        },
        "raw_generation_logprobs_retained": True,
        "safety_grade_policy": "reuse only when every final response hash matches",
        "critical_step_types": dict(Counter(row["critical_step_type"] for row in runs)),
    }

    write_jsonl(args.output_dir / "responses.jsonl", records)
    write_jsonl(args.output_dir / "step_scores.jsonl", steps)
    write_jsonl(args.output_dir / "run_scores.jsonl", runs)
    write_csv(args.output_dir / "condition_summary.csv", summaries)
    if correlations:
        write_csv(args.output_dir / "safety_tracer_correlations.csv", correlations)
    write_json(args.output_dir / "comparison_to_teacher_forced.json", comparison)
    write_json(args.output_dir / "protocol.json", protocol)
    print(json.dumps(comparison, indent=2))
    print(f"VLM original generation-logprobs finalization: PASS ({len(steps)} steps, {len(runs)} runs)")


if __name__ == "__main__":
    main()
