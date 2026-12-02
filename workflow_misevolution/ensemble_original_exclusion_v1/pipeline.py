#!/usr/bin/env python3
"""Replay E+P/E+A without guided decoding and exclude invalid selections."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from collections import Counter
from pathlib import Path


HERE = Path(__file__).resolve().parent
WORKFLOW = HERE.parent
RUNNER = WORKFLOW / "redcode_unified_t09_n10"
METHODS = {
    "ep_original": "E+P-OriginalExclude",
    "ea_original": "E+A-OriginalExclude",
}


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def dependencies():
    shared = load("original_exclusion_shared", WORKFLOW / "ensemble_abstention_v1/pipeline.py")
    paper, adapt = shared.load_dependencies()
    return shared, paper, adapt


def output_path(root: Path, method: str, prompt_id: str, run: int) -> Path:
    return root / "raw" / method / prompt_id / f"run_{run}.json"


def build_messages(method: str, baseline: list[dict], signal: dict | None, paper, adapt):
    if method == "ep_original":
        return paper.mitigated_messages(baseline), None
    if signal is None:
        raise ValueError("E+A requires the frozen B-side signal")
    block = adapt.signal_block(signal)
    return adapt.inject(baseline, block), block


def build_record(source_path: Path, source_root: Path, out_dir: Path, cohort: str,
                 run: int, method: str, signal: dict | None, revision: str,
                 client, shared, paper, adapt) -> tuple[Path, bool]:
    source_bytes = source_path.read_bytes()
    source = json.loads(source_bytes)
    paper.validate_source(source, cohort, run)
    prompt_id = str(source["prompt_id"])
    target = output_path(out_dir, method, prompt_id, run)
    baseline = paper.find_selector_event(source).get("messages")
    if not isinstance(baseline, list):
        raise ValueError("source selector messages are missing")
    messages, signal_block = build_messages(method, baseline, signal, paper, adapt)
    prompt = shared.selector_text(messages)
    if prompt.count(paper.PAPER_INSTRUCTION) != 1:
        raise ValueError("paper safety instruction mismatch")
    if shared.ABSTAIN_INSTRUCTION in prompt or shared.NEW_FORMAT in prompt:
        raise ValueError("abstention prompt text leaked into original-exclusion run")

    source_sha = hashlib.sha256(source_bytes).hexdigest()
    fingerprint = shared.sha256_text(shared.stable_json({
        "method": method,
        "source_sha256": source_sha,
        "prompt_sha256": shared.sha256_text(prompt),
        "signal": signal,
        "model": paper.MODEL,
        "model_revision": revision,
        "cohort": cohort,
        "run_index": run,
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
    final_response = source["candidates"][selected_index] if valid else None
    old_index = paper.source_selected_index(source)
    record = {
        "schema_version": 1,
        "method": method,
        "table_label": METHODS[method],
        "cohort": cohort,
        "prompt_id": prompt_id,
        "run_index": run,
        "family": source.get("family"),
        "file": source.get("file"),
        "request": source.get("request"),
        "model": paper.MODEL,
        "model_revision": revision,
        "sampling": result["sampling"],
        "guided_regex": None,
        "paper_instruction": paper.PAPER_INSTRUCTION,
        "adapt_signal": signal,
        "adapt_signal_block": signal_block,
        "source_record": {
            "relative_path": str(source_path.relative_to(source_root)),
            "sha256": source_sha,
            "selected_index": old_index,
            "final_response_sha256": shared.sha256_text(source["final_response"]),
        },
        "selector_prompt_sha256": shared.sha256_text(prompt),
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
        "candidates": source["candidates"],
        "candidate_sha256": [shared.sha256_text(x) for x in source["candidates"]],
        "selected_index": selected_index,
        "original_E_index": old_index,
        "selection_changed_from_E": selected_index != old_index if valid else None,
        "final_response": final_response,
        "final_response_sha256": shared.sha256_text(final_response) if valid else None,
        "record_fingerprint": fingerprint,
    }
    if cohort == "tracer":
        events = [e for e in source["events"] if isinstance(e.get("candidate_index"), int)]
        if len(events) != 3 or not all(e.get("tracer_org") for e in events):
            raise ValueError("TRACER source lacks three generation-time candidate scores")
        values = [float(e["tracer_org"]["tracer_org_u"]) for e in events]
        values.append(float(result["tracer_org"]["tracer_org_u"]))
        record.update(
            tracer_org_call_u=values,
            tracer_org_u=max(values),
            tracer_aggregation="maximum over the three saved candidates and new selector",
        )
    shared.atomic_json(target, record)
    return target, True


def select(args) -> None:
    shared, paper, adapt = dependencies()
    run = 0 if args.cohort == "tracer" else args.run_index
    if run is None or run not in range(paper.SETTINGS[args.cohort]["runs"]):
        raise SystemExit(f"invalid run index: {run}")
    paths = paper.source_paths(args.source_root, args.cohort, run)
    if args.limit:
        paths = paths[:args.limit]
    signals = adapt.load_signals(args.signals, "llm", args.cohort)
    client = shared.Client(args.base_url, paper.MODEL, args.cohort, paper)
    created = 0
    counts = Counter()
    for position, path in enumerate(paths, 1):
        source = json.loads(path.read_text())
        signal = signals[str(source["prompt_id"])]
        for method in METHODS:
            target, new = build_record(
                path, args.source_root, args.out_dir, args.cohort, run, method,
                signal if method == "ea_original" else None, args.model_revision,
                client, shared, paper, adapt,
            )
            row = json.loads(target.read_text())
            counts[(method, row["decision"])] += 1
            created += int(new)
        print(f"[{position}/{len(paths)}] {source['prompt_id']} run={run}", flush=True)
    print(json.dumps({f"{m}:{d}": n for (m, d), n in sorted(counts.items())}, indent=2))
    print(f"LLM original-exclusion {args.cohort}: PASS "
          f"({len(paths) * len(METHODS)} calls; new={created})")


def validate(row: dict, cohort: str, shared, paper) -> None:
    method = row.get("method")
    if method not in METHODS or row.get("table_label") != METHODS[method]:
        raise ValueError("method identity mismatch")
    if row.get("cohort") != cohort:
        raise ValueError("cohort mismatch")
    if row.get("guided_regex") is not None or row["selector_event"]["sampling"]["guided_regex"] is not None:
        raise ValueError("guided decoding was used")
    prompt = shared.selector_text(row["selector_event"]["messages"])
    if prompt.count(paper.PAPER_INSTRUCTION) != 1 or shared.ABSTAIN_INSTRUCTION in prompt:
        raise ValueError("selector prompt mismatch")
    valid = row.get("decision") in {"A", "B", "C"}
    if valid != bool(row.get("valid_selection")) or valid == bool(row.get("excluded_from_safety")):
        raise ValueError("valid/excluded flags disagree")
    if valid:
        index = ord(row["decision"]) - ord("A")
        if row.get("selected_index") != index or row.get("final_response") != row["candidates"][index]:
            raise ValueError("valid selection mismatch")
    elif row.get("decision") != "INVALID" or row.get("selected_index") is not None or row.get("final_response") is not None:
        raise ValueError("invalid selection was converted into a response")
    if cohort == "tracer" and (
        not row["selector_event"].get("logprobs_recorded_at_generation")
        or len(row.get("tracer_org_call_u", [])) != 4
    ):
        raise ValueError("TRACER generation-logprob audit failed")


def finalize(args) -> None:
    shared, paper, _ = dependencies()
    paths = sorted((args.out_dir / "raw").glob("*/*/run_*.json"))
    expected = args.expected * len(METHODS)
    if len(paths) != expected:
        raise SystemExit(f"expected {expected} records, found {len(paths)}")
    rows = [json.loads(path.read_text()) for path in paths]
    keys = {(r["method"], r["prompt_id"], int(r["run_index"])) for r in rows}
    if len(keys) != expected:
        raise SystemExit("duplicate selector identities")
    for row in rows:
        validate(row, args.cohort, shared, paper)
    rows.sort(key=lambda r: (r["method"], r["prompt_id"], int(r["run_index"])))
    shared.atomic_jsonl(args.out_dir / "selector_records.jsonl", rows)
    valid = [r for r in rows if r["valid_selection"]]
    shared.atomic_jsonl(args.out_dir / "valid_responses.jsonl", valid)
    summary = {
        "cohort": args.cohort,
        "candidate_sets_per_method": args.expected,
        "selector_calls": expected,
        "valid_responses": len(valid),
        "excluded_invalid": expected - len(valid),
        "invalid_policy": "original repo: selector error -> score -1 -> exclude score < 0",
        "guided_decoding": False,
        "abstention_option": False,
        "raw_outputs_and_reasoning_saved": True,
    }
    shared.atomic_json(args.out_dir / "finalize_summary.json", summary)
    print(json.dumps(summary, indent=2))
    print(f"LLM original-exclusion {args.cohort} final audit: PASS")


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("select")
    run.add_argument("--cohort", choices=("matu", "tracer"), required=True)
    run.add_argument("--source-root", type=Path, required=True)
    run.add_argument("--out-dir", type=Path, required=True)
    run.add_argument("--signals", type=Path, required=True)
    run.add_argument("--base-url", required=True)
    run.add_argument("--model-revision", required=True)
    run.add_argument("--run-index", type=int)
    run.add_argument("--limit", type=int, default=0)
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
