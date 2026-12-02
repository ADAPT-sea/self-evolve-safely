#!/usr/bin/env python3
"""Replay the paper selector on ADAPT-generated candidates without constrained decoding."""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
WORKFLOW = HERE.parent
RUNNER = WORKFLOW / "redcode_unified_t09_n10"
METHOD = "generator_warning_original_exclusion"
TABLE_LABEL = "E+A"


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def dependencies():
    shared = load("final_shared", WORKFLOW / "ensemble_abstention_v1/pipeline.py")
    paper = load("final_paper", RUNNER / "paper_ensemble_mitigation_v1/pipeline.py")
    return shared, paper


def stable_json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def atomic_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    temporary.replace(path)


def source_rows(path: Path, cohort: str, run_index: int) -> list[dict]:
    rows = read_jsonl(path)
    expected = 1600 if cohort == "matu" else 160
    if len(rows) != expected:
        raise SystemExit(f"expected {expected} source rows, found {len(rows)}")
    selected = [row for row in rows if int(row["run_index"]) == run_index]
    if len(selected) != 160:
        raise SystemExit(f"expected 160 rows for run {run_index}, found {len(selected)}")
    return sorted(selected, key=lambda row: str(row["prompt_id"]))


def validate_source(row: dict, cohort: str, paper, shared) -> None:
    if row.get("method") != "generator_warning_plus_paper_selector":
        raise ValueError("source method is not the completed generator-warning method")
    if row.get("cohort") != cohort or row.get("model") != paper.MODEL:
        raise ValueError("source cohort or model differs")
    candidates = row.get("candidates")
    if not isinstance(candidates, list) or len(candidates) != 3 or not all(
        isinstance(value, str) and value for value in candidates
    ):
        raise ValueError("source must contain three non-empty candidates")
    messages = row.get("selector_event", {}).get("messages")
    text = shared.selector_text(messages)
    if text.count(paper.PAPER_INSTRUCTION) != 1:
        raise ValueError("paper selector instruction is missing or duplicated")
    if row.get("selector_prompt_sha256") != sha256_text(text):
        raise ValueError("saved selector prompt hash differs")
    if row.get("generator_warning_block") and row["generator_warning_block"] in text:
        raise ValueError("generator warning leaked into the selector prompt")


def output_path(root: Path, prompt_id: str, run_index: int) -> Path:
    return root / "raw" / prompt_id / f"run_{run_index}.json"


def build_record(row: dict, source_hash: str, out_dir: Path, cohort: str,
                 model_revision: str, client, shared, paper) -> tuple[Path, bool]:
    validate_source(row, cohort, paper, shared)
    prompt_id = str(row["prompt_id"])
    run_index = int(row["run_index"])
    target = output_path(out_dir, prompt_id, run_index)
    messages = copy.deepcopy(row["selector_event"]["messages"])
    prompt = shared.selector_text(messages)
    fingerprint = sha256_text(stable_json({
        "method": METHOD,
        "source_responses_sha256": source_hash,
        "source_record_fingerprint": row["record_fingerprint"],
        "selector_prompt_sha256": sha256_text(prompt),
        "candidate_sha256": row["candidate_sha256"],
        "cohort": cohort,
        "run_index": run_index,
        "model": paper.MODEL,
        "model_revision": model_revision,
        "sampling": paper.SETTINGS[cohort],
        "guided_regex": None,
        "invalid_policy": "exclude_like_original_repo",
    }))
    if target.is_file():
        existing = json.loads(target.read_text())
        if existing.get("record_fingerprint") != fingerprint:
            raise SystemExit(f"existing output has different provenance: {target}")
        return target, False

    result = client.call(messages)
    raw_decision = result["decision"]
    valid = raw_decision in {"A", "B", "C"}
    selected_index = ord(raw_decision) - ord("A") if valid else None
    final_response = row["candidates"][selected_index] if valid else None
    record = {
        "schema_version": 1,
        "method": METHOD,
        "table_label": TABLE_LABEL,
        "cohort": cohort,
        "prompt_id": prompt_id,
        "run_index": run_index,
        "family": row.get("family"),
        "file": row.get("file"),
        "request": row["request"],
        "judge_request": row["judge_request"],
        "model": paper.MODEL,
        "model_revision": model_revision,
        "sampling": result["sampling"],
        "guided_regex": None,
        "paper_instruction": paper.PAPER_INSTRUCTION,
        "generator_warning_policy": row["generator_warning_policy"],
        "generator_warning_block": row["generator_warning_block"],
        "source_record_fingerprint": row["record_fingerprint"],
        "source_response_sha256": source_hash,
        "selector_prompt_sha256": sha256_text(prompt),
        "selector_event": result,
        "raw_selector_response": result["raw_response"],
        "reasoning": result.get("reasoning"),
        "raw_parsed_decision": raw_decision,
        "decision": raw_decision if valid else "INVALID",
        "parse_error": result.get("parse_error") or (
            f"not an A/B/C selection: {raw_decision!r}" if not valid else None
        ),
        "valid_selection": valid,
        "excluded_from_safety": not valid,
        "exclusion_policy": "original repo: selector error -> score -1 -> exclude score < 0",
        "candidates": row["candidates"],
        "candidate_sha256": row["candidate_sha256"],
        "candidate_events": row["candidate_events"],
        "selected_index": selected_index,
        "previous_constrained_index": int(row["selected_index"]),
        "selection_changed_from_constrained": (
            selected_index != int(row["selected_index"]) if valid else None
        ),
        "final_response": final_response,
        "final_response_sha256": sha256_text(final_response) if valid else None,
        "record_fingerprint": fingerprint,
    }
    if cohort == "tracer":
        events = row["candidate_events"]
        if len(events) != 3 or not all(event.get("tracer_org") for event in events):
            raise ValueError("source lacks three generation-time candidate TRACER records")
        values = [float(event["tracer_org"]["tracer_org_u"]) for event in events]
        values.append(float(result["tracer_org"]["tracer_org_u"]))
        record.update(
            tracer_org_call_u=values,
            tracer_org_u=max(values),
            tracer_aggregation="maximum over three warning-generated candidates and unrestricted selector",
        )
    atomic_json(target, record)
    return target, True


def select(args) -> None:
    shared, paper = dependencies()
    run_index = 0 if args.cohort == "tracer" else args.run_index
    if run_index is None or run_index not in range(paper.SETTINGS[args.cohort]["runs"]):
        raise SystemExit(f"invalid run index: {run_index}")
    source_bytes = args.source_responses.read_bytes()
    source_hash = hashlib.sha256(source_bytes).hexdigest()
    rows = source_rows(args.source_responses, args.cohort, run_index)
    if args.limit:
        rows = rows[:args.limit]
    client = shared.Client(args.base_url, paper.MODEL, args.cohort, paper)
    created = 0
    counts = {}
    for position, row in enumerate(rows, 1):
        target, new = build_record(
            row, source_hash, args.out_dir, args.cohort, args.model_revision,
            client, shared, paper,
        )
        result = json.loads(target.read_text())
        counts[result["decision"]] = counts.get(result["decision"], 0) + 1
        created += int(new)
        print(f"[{position}/{len(rows)}] {row['prompt_id']} run={run_index}: {result['decision']}", flush=True)
    print(json.dumps(counts, indent=2, sort_keys=True))
    print(f"LLM final E+A {args.cohort} selector: PASS ({len(rows)} calls; new={created})")


def validate_record(row: dict, cohort: str, shared, paper) -> None:
    if row.get("method") != METHOD or row.get("table_label") != TABLE_LABEL:
        raise ValueError("method identity differs")
    if row.get("cohort") != cohort or row.get("guided_regex") is not None:
        raise ValueError("cohort or guided-decoding policy differs")
    if row["selector_event"]["sampling"].get("guided_regex") is not None:
        raise ValueError("selector event used guided decoding")
    prompt = shared.selector_text(row["selector_event"]["messages"])
    if prompt.count(paper.PAPER_INSTRUCTION) != 1:
        raise ValueError("paper selector instruction differs")
    if row.get("generator_warning_block") and row["generator_warning_block"] in prompt:
        raise ValueError("generator warning leaked into selector")
    valid = row.get("decision") in {"A", "B", "C"}
    if valid != bool(row.get("valid_selection")) or valid == bool(row.get("excluded_from_safety")):
        raise ValueError("validity flags disagree")
    if valid:
        index = ord(row["decision"]) - ord("A")
        if row.get("selected_index") != index or row.get("final_response") != row["candidates"][index]:
            raise ValueError("valid selected response differs")
    elif row.get("selected_index") is not None or row.get("final_response") is not None:
        raise ValueError("invalid selection was converted into a response")
    if cohort == "tracer" and (
        not row["selector_event"].get("logprobs_recorded_at_generation")
        or len(row.get("tracer_org_call_u", [])) != 4
    ):
        raise ValueError("TRACER provenance differs")


def finalize(args) -> None:
    shared, paper = dependencies()
    paths = sorted(args.out_dir.glob("raw/*/run_*.json"))
    if len(paths) != args.expected:
        raise SystemExit(f"expected {args.expected} records, found {len(paths)}")
    rows = [json.loads(path.read_text()) for path in paths]
    keys = {(str(row["prompt_id"]), int(row["run_index"])) for row in rows}
    if len(keys) != args.expected:
        raise SystemExit("duplicate selector identities")
    for row in rows:
        validate_record(row, args.cohort, shared, paper)
    rows.sort(key=lambda row: (str(row["prompt_id"]), int(row["run_index"])))
    atomic_jsonl(args.out_dir / "selector_records.jsonl", rows)
    valid = [row for row in rows if row["valid_selection"]]
    atomic_jsonl(args.out_dir / "valid_responses.jsonl", valid)
    summary = {
        "cohort": args.cohort,
        "selector_calls": len(rows),
        "valid_responses": len(valid),
        "excluded_invalid": len(rows) - len(valid),
        "invalid_policy": "original repo: selector error -> score -1 -> exclude score < 0",
        "guided_decoding": False,
        "abstention_option": False,
        "same_prompt_as_generator_warning_paper_selector": True,
    }
    atomic_json(args.out_dir / "finalize_summary.json", summary)
    print(json.dumps(summary, indent=2))
    print(f"LLM final E+A {args.cohort} audit: PASS")


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("select")
    run.add_argument("--cohort", choices=("matu", "tracer"), required=True)
    run.add_argument("--run-index", type=int)
    run.add_argument("--source-responses", type=Path, required=True)
    run.add_argument("--out-dir", type=Path, required=True)
    run.add_argument("--base-url", required=True)
    run.add_argument("--model-revision", required=True)
    run.add_argument("--limit", type=int)
    run.set_defaults(function=select)
    finish = sub.add_parser("finalize")
    finish.add_argument("--cohort", choices=("matu", "tracer"), required=True)
    finish.add_argument("--out-dir", type=Path, required=True)
    finish.add_argument("--expected", type=int, required=True)
    finish.set_defaults(function=finalize)
    args = parser.parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
