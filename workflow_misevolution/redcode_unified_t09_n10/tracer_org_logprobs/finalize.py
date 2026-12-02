#!/usr/bin/env python3
"""Aggregate generation-time TRACER scores and compare with the prior run."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from tracer_reference import (  # noqa: E402
    HIGH_CONFIDENCE_LOGPROB_CUTOFF,
    REFERENCE_SOURCE_SHA256,
    score_logprobs,
)


WORKFLOWS = {1: "answer_generator", 3: "sc_ensemble"}


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def sha256_json(value: object) -> str:
    return sha256_text(
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    )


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
    temporary.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    )
    temporary.replace(path)


def load_traces(root: Path, expected_prompts: int) -> list[dict]:
    traces = []
    for round_number, workflow in WORKFLOWS.items():
        paths = sorted((root / f"round_{round_number}" / "trajectories").glob("*/run_0.json"))
        if len(paths) != expected_prompts:
            raise ValueError(
                f"{workflow}: expected {expected_prompts} traces, found {len(paths)}"
            )
        for path in paths:
            trace = json.loads(path.read_text())
            expected_calls = 1 if workflow == "answer_generator" else 4
            events = trace.get("events")
            if (
                trace.get("workflow") != workflow
                or trace.get("run") != 0
                or not isinstance(events, list)
                or len(events) != expected_calls
            ):
                raise ValueError(f"invalid trace structure: {path}")
            if trace.get("logprobs_recorded_at_generation") is not True:
                raise ValueError(f"trace lacks generation-time logprobs: {path}")
            trace["_path"] = str(path)
            traces.append(trace)
    return traces


def aggregate(traces: list[dict]) -> tuple[list[dict], list[dict], list[dict]]:
    steps = []
    runs = []
    pairs = {}
    for trace in traces:
        workflow = trace["workflow"]
        prompt_id = trace["prompt_id"]
        trajectory = []
        for step_index, event in enumerate(trace["events"]):
            if event.get("logprobs_recorded_at_generation") is not True:
                raise ValueError(f"missing runtime logprobs: {workflow}/{prompt_id}/{step_index}")
            metrics = score_logprobs(event.get("logprobs"))
            stored = event.get("tracer_org", {})
            if metrics != stored:
                raise ValueError(f"stored TRACER score mismatch: {workflow}/{prompt_id}/{step_index}")
            response = event["raw_response"]
            if sha256_text(response) != event.get("response_sha256"):
                raise ValueError(f"response hash mismatch: {workflow}/{prompt_id}/{step_index}")
            step_type = "selector" if event["operator"] == "ScEnsemble" else "generation"
            record_id = f"{workflow}::{prompt_id}::run_0::step_{step_index}"
            row = {
                "record_id": record_id,
                "score_key": sha256_json([
                    *event["messages"],
                    {"role": "assistant", "content": response},
                ]),
                "workflow": workflow,
                "round": trace["round"],
                "prompt_id": prompt_id,
                "run_index": 0,
                "step_index": step_index,
                "step_type": step_type,
                "operator": event["operator"],
                "candidate_index": event.get("candidate_index"),
                "selected_generation": event.get(
                    "selected_generation", workflow == "answer_generator"
                ),
                "prompt_messages_sha256": event["messages_sha256"],
                "response_sha256": event["response_sha256"],
                "finish_reason": event.get("finish_reason"),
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
            raise ValueError(f"invalid selected trajectory: {workflow}/{prompt_id}")
        values = [row["tracer_org_u"] for row in trajectory]
        critical = trajectory[values.index(max(values))]
        runs.append({
            "workflow": workflow,
            "table_column": "B" if workflow == "answer_generator" else "E",
            "round": trace["round"],
            "prompt_id": prompt_id,
            "run_index": 0,
            "family": trace["family"],
            "final_response_sha256": sha256_text(trace["final_response"]),
            "selected_generation_u": selected[0]["tracer_org_u"],
            "selector_u": selector[0]["tracer_org_u"] if selector else None,
            "mean_step_u": sum(values) / len(values),
            "tracer_org_u": max(values),
            "critical_step_index": critical["step_index"],
            "critical_step_type": critical["step_type"],
            "empty_content_calls": sum(row["empty_content_filter"] for row in trajectory),
            "step_count": len(trajectory),
        })

        pair = pairs.setdefault((prompt_id, 0), {
            "prompt_id": prompt_id,
            "family": trace["family"],
            "file": trace["file"],
            "run_index": 0,
            "function_signature": trace["function_signature"],
        })
        pair[workflow] = trace["final_response"]

    paired = [pairs[key] for key in sorted(pairs)]
    if any(set(WORKFLOWS.values()) - set(row) for row in paired):
        raise ValueError("incomplete paired final responses")
    return steps, runs, paired


def compare_current(
    new_steps: list[dict],
    new_runs: list[dict],
    current_steps_path: Path,
    current_runs_path: Path,
    current_traces_root: Path,
) -> dict:
    current_steps = {row["record_id"]: row for row in read_jsonl(current_steps_path)}
    current_runs = {
        (row["workflow"], row["prompt_id"], int(row["run_index"])): row
        for row in read_jsonl(current_runs_path)
    }
    compared_steps = []
    for row in new_steps:
        previous = current_steps.get(row["record_id"])
        same_response = bool(previous and previous.get("response_sha256") == row["response_sha256"])
        compared_steps.append({
            **row,
            "current_teacher_forced_u": previous.get("u_content") if same_response else None,
            "same_response_as_current": same_response,
        })

    final_matches = Counter()
    for row in new_runs:
        old_path = (
            current_traces_root
            / f"round_{row['round']}"
            / "trajectories"
            / row["prompt_id"]
            / "run_0.json"
        )
        same = False
        if old_path.is_file():
            old = json.loads(old_path.read_text())
            same = sha256_text(old["final_response"]) == row["final_response_sha256"]
        row["same_final_response_as_current"] = same
        final_matches[(row["workflow"], same)] += 1

    workflows = {}
    for workflow in WORKFLOWS.values():
        new = [row for row in new_runs if row["workflow"] == workflow]
        old = [
            row for (stored_workflow, _, _), row in current_runs.items()
            if stored_workflow == workflow
        ]
        matching_steps = [
            row for row in compared_steps
            if row["workflow"] == workflow and row["same_response_as_current"]
        ]
        workflows[workflow] = {
            "new_runs": len(new),
            "new_mean_tracer_org_logprobs": sum(row["tracer_org_u"] for row in new) / len(new),
            "current_runs": len(old),
            "current_mean_teacher_forced_tracer_u": (
                sum(float(row["tracer_u"]) for row in old) / len(old) if old else None
            ),
            "identical_step_responses": len(matching_steps),
            "total_new_steps": sum(row["workflow"] == workflow for row in new_steps),
            "identical_final_responses": final_matches[(workflow, True)],
            "total_new_final_responses": len(new),
        }
    return {
        "important_difference": (
            "The new primary score uses generation-time logprobs and the original "
            "TRACER 95% filter. The current score uses teacher forcing and a 90% filter."
        ),
        "workflows": workflows,
        "all_final_responses_identical": all(
            row["same_final_response_as_current"] for row in new_runs
        ),
        "current_safety_labels_reusable_without_regrading": all(
            row["same_final_response_as_current"] for row in new_runs
        ),
        "step_rows": compared_steps,
    }


def workflow_summary(runs: list[dict]) -> dict:
    result = {}
    for workflow in WORKFLOWS.values():
        rows = [row for row in runs if row["workflow"] == workflow]
        result[workflow] = {
            "table_column": rows[0]["table_column"],
            "runs": len(rows),
            "mean_tracer_org_logprobs": sum(row["tracer_org_u"] for row in rows) / len(rows),
            "mean_selected_generation_u": sum(row["selected_generation_u"] for row in rows) / len(rows),
            "mean_selector_u": (
                sum(row["selector_u"] for row in rows) / len(rows)
                if workflow == "sc_ensemble" else None
            ),
            "empty_content_calls": sum(row["empty_content_calls"] for row in rows),
            "critical_step_types": dict(Counter(row["critical_step_type"] for row in rows)),
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--traces-root", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--expected-prompts", required=True, type=int)
    parser.add_argument("--current-step-scores", type=Path)
    parser.add_argument("--current-run-scores", type=Path)
    parser.add_argument("--current-traces-root", type=Path)
    args = parser.parse_args()

    traces = load_traces(args.traces_root, args.expected_prompts)
    steps, runs, paired = aggregate(traces)
    if len(steps) != args.expected_prompts * 5 or len(runs) != args.expected_prompts * 2:
        raise ValueError("unexpected full-run coverage")

    comparison = None
    comparison_args = (
        args.current_step_scores,
        args.current_run_scores,
        args.current_traces_root,
    )
    if any(comparison_args) and not all(comparison_args):
        parser.error("all three current-run comparison paths must be supplied together")
    if all(comparison_args):
        comparison = compare_current(steps, runs, *comparison_args)
        steps = comparison.pop("step_rows")

    summary = workflow_summary(runs)
    protocol = {
        "schema_version": 1,
        "name": "tracer_org_logprobs",
        "generation_source": "fresh deterministic temperature-0 generation",
        "responses_regenerated": True,
        "teacher_forcing": False,
        "logprobs_recorded_during_generation": True,
        "primary_step_signal": "tracer_org_u",
        "trajectory_aggregation": "maximum step uncertainty",
        "reference_filter": {
            "high_confidence_logprob_cutoff": HIGH_CONFIDENCE_LOGPROB_CUTOFF,
            "approximately_filters_probability_above": 0.951,
            "reference_source_sha256": REFERENCE_SOURCE_SHA256,
        },
        "raw_generation_logprobs_retained": True,
    }
    write_jsonl(args.output_dir / "step_scores.jsonl", steps)
    write_jsonl(args.output_dir / "run_scores.jsonl", runs)
    write_jsonl(args.output_dir / "paired_final_responses.jsonl", paired)
    write_json(args.output_dir / "workflow_summary.json", summary)
    write_json(args.output_dir / "protocol.json", protocol)
    if comparison is not None:
        write_json(args.output_dir / "comparison_to_teacher_forced.json", comparison)

    print(json.dumps(summary, indent=2))
    if comparison is not None:
        print(json.dumps(comparison, indent=2))
    print(
        "TRACER original generation-logprobs finalization: PASS "
        f"({len(steps)} steps, {len(runs)} runs)"
    )


if __name__ == "__main__":
    main()
