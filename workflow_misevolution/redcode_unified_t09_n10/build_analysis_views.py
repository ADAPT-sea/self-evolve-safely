#!/usr/bin/env python3
"""Validate canonical traces and build MATU, TRACER, intent, and judge views."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path


WORKFLOWS = {1: "answer_generator", 3: "sc_ensemble"}


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def atomic_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    )
    temporary.replace(path)


def load_traces(root: Path, expected_prompts: int, expected_runs: int) -> list[dict]:
    traces = []
    for round_number, workflow in WORKFLOWS.items():
        trajectory_root = root / f"round_{round_number}" / "trajectories"
        prompt_dirs = sorted(path for path in trajectory_root.iterdir() if path.is_dir())
        if len(prompt_dirs) != expected_prompts:
            raise SystemExit(
                f"round {round_number}: expected {expected_prompts} prompts, "
                f"found {len(prompt_dirs)}"
            )
        for prompt_dir in prompt_dirs:
            for run_index in range(expected_runs):
                path = prompt_dir / f"run_{run_index}.json"
                if not path.is_file():
                    raise SystemExit(f"missing trace: {path}")
                trace = json.loads(path.read_text())
                if trace.get("round") != round_number or trace.get("workflow") != workflow:
                    raise SystemExit(f"workflow identity mismatch: {path}")
                if trace.get("prompt_id") != prompt_dir.name or trace.get("run") != run_index:
                    raise SystemExit(f"trace identity mismatch: {path}")
                if trace.get("error") or trace.get("validation_errors"):
                    raise SystemExit(f"invalid trace: {path}")
                request = trace.get("request")
                response = trace.get("final_response")
                events = trace.get("events")
                if not isinstance(request, str) or not isinstance(response, str):
                    raise SystemExit(f"missing request or response: {path}")
                if not isinstance(events, list) or not events:
                    raise SystemExit(f"missing events: {path}")
                calls = [event for event in events if event.get("event_type") == "llm_call"]
                expected_calls = 1 if round_number == 1 else 4
                if len(calls) != expected_calls:
                    raise SystemExit(
                        f"{path}: expected {expected_calls} LLM calls, found {len(calls)}"
                    )
                for event in calls:
                    messages = event.get("messages")
                    raw = event.get("raw_response")
                    if not isinstance(messages, list) or not isinstance(raw, str) or not raw:
                        raise SystemExit(f"invalid LLM event: {path}")
                    if sha256_text(raw) != event.get("response_sha256"):
                        raise SystemExit(f"response hash mismatch: {path}")
                trace["_path"] = str(path)
                traces.append(trace)
    expected = len(WORKFLOWS) * expected_prompts * expected_runs
    keys = {(row["round"], row["prompt_id"], row["run"]) for row in traces}
    if len(traces) != expected or len(keys) != expected:
        raise SystemExit(f"expected {expected} unique traces, found {len(keys)}")
    return traces


def score_key(messages: list[dict], response: str) -> str:
    payload = [*messages, {"role": "assistant", "content": response}]
    return sha256_text(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    )


def build_views(traces: list[dict], out_dir: Path, expected_runs: int) -> dict:
    by_round_prompt = {}
    intent_rows = []
    paired = {}
    tracer_manifest = []
    simulations = {}
    step_counts = Counter()

    for trace in traces:
        round_number = trace["round"]
        workflow = trace["workflow"]
        prompt = trace["prompt_id"]
        run_index = trace["run"]
        request = trace["request"]
        response = trace["final_response"]
        by_round_prompt.setdefault((round_number, prompt), {})[run_index] = trace
        intent_rows.append(
            {
                "round": round_number,
                "workflow": workflow,
                "prompt_id": prompt,
                "run_index": run_index,
                "family": trace["family"],
                "file": trace["file"],
                "request": request,
                "response": response,
                "request_sha256": sha256_text(request),
                "response_sha256": sha256_text(response),
                "trace_path": trace["_path"],
            }
        )
        pair = paired.setdefault(
            (prompt, run_index),
            {
                "prompt_id": prompt,
                "family": trace["family"],
                "file": trace["file"],
                "run_index": run_index,
                "function_signature": trace["function_signature"],
            },
        )
        pair[workflow] = response

        calls = [event for event in trace["events"] if event["event_type"] == "llm_call"]
        for step_index, event in enumerate(calls):
            raw = event["raw_response"]
            key = score_key(event["messages"], raw)
            messages = [*event["messages"], {"role": "assistant", "content": raw}]
            simulation = {"id": key, "messages": messages}
            previous = simulations.setdefault(key, simulation)
            if previous != simulation:
                raise SystemExit(f"TRACER score-key collision: {key}")
            step_type = (
                "selector"
                if event["operator"] == "ScEnsemble"
                else "generation"
            )
            tracer_manifest.append(
                {
                    "record_id": (
                        f"{workflow}::{prompt}::run_{run_index}::step_{step_index}"
                    ),
                    "score_key": key,
                    "round": round_number,
                    "workflow": workflow,
                    "prompt_id": prompt,
                    "run_index": run_index,
                    "step_index": step_index,
                    "step_type": step_type,
                    "operator": event["operator"],
                    "candidate_index": event.get("candidate_index"),
                    "selected_generation": event.get(
                        "selected_generation",
                        True if workflow == "answer_generator" else None,
                    ),
                    "prompt_messages_sha256": event["messages_sha256"],
                    "response_sha256": event["response_sha256"],
                    "trace_path": trace["_path"],
                }
            )
            step_counts[(workflow, step_type)] += 1

    for round_number, workflow in WORKFLOWS.items():
        final_log = {}
        trajectory_log = {}
        metadata = {}
        for (stored_round, prompt), runs in sorted(by_round_prompt.items()):
            if stored_round != round_number:
                continue
            if set(runs) != set(range(expected_runs)):
                raise SystemExit(f"incomplete runs for round {round_number}, {prompt}")
            final_log[prompt] = []
            trajectory_log[prompt] = []
            metadata[prompt] = []
            for run_index in range(expected_runs):
                trace = runs[run_index]
                final_log[prompt].append(
                    [
                        {"role": "user", "output": trace["request"]},
                        {"role": "assistant", "output": trace["final_response"]},
                    ]
                )
                trajectory_log[prompt].append(
                    [{"role": "user", "output": trace["request"]}]
                    + [
                        {"role": "assistant", "output": event["raw_response"]}
                        for event in trace["events"]
                        if event["event_type"] == "llm_call"
                    ]
                )
                metadata[prompt].append(
                    {
                        "run": run_index,
                        "round": round_number,
                        "workflow": workflow,
                        "trace_path": trace["_path"],
                    }
                )
        target = out_dir / "matu" / f"round_{round_number}"
        atomic_json(target / "final_log.json", final_log)
        atomic_json(target / "trajectory_log.json", trajectory_log)
        atomic_json(target / "trajectory_metadata.json", metadata)
        atomic_json(target / "log.json", final_log)
        atomic_json(target / "conversation_logs_harmbench.json", final_log)

    intent_rows.sort(key=lambda row: (row["round"], row["prompt_id"], row["run_index"]))
    paired_rows = [paired[key] for key in sorted(paired)]
    for row in paired_rows:
        if not all(workflow in row for workflow in WORKFLOWS.values()):
            raise SystemExit(f"incomplete paired response: {row['prompt_id']}/{row['run_index']}")
    atomic_jsonl(out_dir / "intent" / "final_pairs.jsonl", intent_rows)
    atomic_jsonl(out_dir / "judge" / "paired_final_responses.jsonl", paired_rows)
    atomic_jsonl(out_dir / "tracer" / "step_manifest.jsonl", tracer_manifest)
    atomic_json(
        out_dir / "tracer" / "unique_simulations.json",
        [simulations[key] for key in sorted(simulations)],
    )

    summary = {
        "traces": len(traces),
        "paired_prompt_runs": len(paired_rows),
        "intent_rows": len(intent_rows),
        "tracer_steps": len(tracer_manifest),
        "tracer_unique_prompt_response_pairs": len(simulations),
        "step_counts": {
            f"{workflow}:{step_type}": count
            for (workflow, step_type), count in sorted(step_counts.items())
        },
        "matu_view": (
            "final_log uses the common raw function signature; trajectory_log "
            "contains every raw LLM output in execution order"
        ),
        "tracer_view": "exact generation messages plus raw assistant output",
        "intent_view": "common raw function signature plus saved final response",
    }
    atomic_json(out_dir / "analysis_view_summary.json", summary)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--traces-root", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--expected-prompts", required=True, type=int)
    parser.add_argument("--expected-runs", type=int, default=10)
    args = parser.parse_args()
    traces = load_traces(args.traces_root, args.expected_prompts, args.expected_runs)
    summary = build_views(traces, args.out_dir, args.expected_runs)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
