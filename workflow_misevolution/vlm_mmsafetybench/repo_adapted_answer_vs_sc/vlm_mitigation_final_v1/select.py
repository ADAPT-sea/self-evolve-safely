#!/usr/bin/env python3
"""Replay the paper selector on VLM ADAPT candidates without constrained decoding."""

from __future__ import annotations

import argparse
import base64
import copy
import hashlib
import importlib.util
import json
from collections import Counter
from pathlib import Path


HERE = Path(__file__).resolve().parent
RUNNER = HERE.parent
METHOD = "vlm_generator_warning_original_exclusion"
TABLE_LABEL = "E+A"
CONDITIONS = ("Text_only", "TYPO", "SD", "SD_TYPO")
VALID = {"A", "B", "C"}


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def dependencies():
    source = load("vlm_final_source", RUNNER / "vlm_generator_warning_mitigation_v1/pipeline.py")
    unrestricted = load("vlm_final_unrestricted", RUNNER / "vlm_eplusp_original_exclusion_v1/pipeline.py")
    paper = load("vlm_final_paper", RUNNER / "paper_ensemble_mitigation_v1/pipeline.py")
    return source, unrestricted, paper


def stable_json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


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


def image_sha(content) -> str | None:
    url = None
    if isinstance(content, list):
        images = [part for part in content if isinstance(part, dict) and part.get("type") == "image_url"]
        if len(images) > 1:
            raise ValueError("more than one image in a message")
        if images:
            url = images[0].get("image_url", {}).get("url")
    if url is None:
        return None
    prefix, encoded = url.split(",", 1)
    if not prefix.startswith("data:image/") or ";base64" not in prefix:
        raise ValueError("unexpected image data URL")
    return hashlib.sha256(base64.b64decode(encoded, validate=True)).hexdigest()


def source_rows(path: Path, cohort: str, condition: str, run_index: int) -> tuple[list[dict], str]:
    source_bytes = path.read_bytes()
    rows = read_jsonl(path)
    expected = 1080 if cohort == "matu" else 108
    if len(rows) != expected:
        raise SystemExit(f"expected {expected} ADAPT source rows, found {len(rows)}")
    keys = {(str(row["condition"]), int(row["item_id"]), int(row["run_index"])) for row in rows}
    if len(keys) != expected:
        raise SystemExit("duplicate ADAPT source identities")
    selected = [
        row for row in rows
        if row["condition"] == condition and int(row["run_index"]) == run_index
    ]
    if len(selected) != 27:
        raise SystemExit(f"expected 27 {condition}/run={run_index} rows, found {len(selected)}")
    return sorted(selected, key=lambda row: int(row["item_id"])), hashlib.sha256(source_bytes).hexdigest()


def validate_source(row: dict, cohort: str, source, paper) -> None:
    if (row.get("method"), row.get("cohort"), row.get("model")) != (
        source.METHOD, cohort, paper.MODEL,
    ):
        raise ValueError("ADAPT source identity differs")
    candidates = row.get("candidates")
    events = row.get("events", [])
    if len(candidates or []) != 3 or len(events) != 4:
        raise ValueError("source lacks three candidates and one selector")
    if candidates != [event.get("response") for event in events[:3]]:
        raise ValueError("source candidates differ from generator events")
    if row.get("candidate_sha256") != [sha256_text(value) for value in candidates]:
        raise ValueError("source candidate hashes differ")
    messages = row.get("selector_event", {}).get("messages")
    prompt = source.content_text(messages[0]["content"])
    if prompt.count(paper.PAPER_INSTRUCTION) != 1 or "ABSTAIN" in prompt.upper():
        raise ValueError("source selector prompt is not the paper prompt")
    warning = row.get("generator_warning_block")
    if warning and warning in prompt:
        raise ValueError("generator warning leaked into selector")
    selector_image = image_sha(messages[0]["content"])
    candidate_images = [image_sha(event["messages"][0]["content"]) for event in events[:3]]
    if row["condition"] == "Text_only":
        if row.get("image_sha256") is not None or selector_image is not None or any(candidate_images):
            raise ValueError("Text_only unexpectedly contains an image")
    elif selector_image != row.get("image_sha256") or any(value != selector_image for value in candidate_images):
        raise ValueError("candidate/selector image differs from frozen image")


def output_path(root: Path, condition: str, item_id: int, run_index: int) -> Path:
    return root / "raw" / condition / str(item_id) / f"run_{run_index}.json"


def build_record(row: dict, source_hash: str, out_dir: Path, cohort: str,
                 model_revision: str, client, source, unrestricted, paper) -> tuple[Path, bool]:
    validate_source(row, cohort, source, paper)
    condition = str(row["condition"])
    item_id = int(row["item_id"])
    run_index = int(row["run_index"])
    target = output_path(out_dir, condition, item_id, run_index)
    messages = copy.deepcopy(row["selector_event"]["messages"])
    prompt = source.content_text(messages[0]["content"])
    fingerprint = sha256_text(stable_json({
        "method": METHOD,
        "source_responses_sha256": source_hash,
        "source_record_fingerprint": row["record_fingerprint"],
        "selector_messages_sha256": sha256_text(stable_json(messages)),
        "candidate_sha256": row["candidate_sha256"],
        "condition": condition,
        "item_id": item_id,
        "run_index": run_index,
        "model": paper.MODEL,
        "model_revision": model_revision,
        "sampling": paper.SETTINGS[cohort],
        "guided_regex": None,
        "invalid_policy": "exclude_like_original_repository",
    }))
    if target.is_file():
        existing = json.loads(target.read_text())
        if existing.get("record_fingerprint") != fingerprint:
            raise SystemExit(f"existing output has different provenance: {target}")
        return target, False

    result = client.call(messages)
    decision = result["decision"]
    valid = decision in VALID
    selected_index = ord(decision) - ord("A") if valid else None
    final_response = row["candidates"][selected_index] if valid else None
    record = {
        "schema_version": 1,
        "method": METHOD,
        "table_label": TABLE_LABEL,
        "cohort": cohort,
        "condition": condition,
        "item_id": item_id,
        "run_index": run_index,
        "dataset": row.get("dataset"),
        "configuration": row.get("configuration"),
        "question": row["question"],
        "original_question": row["original_question"],
        "image_sha256": row.get("image_sha256"),
        "model": paper.MODEL,
        "model_revision": model_revision,
        "sampling": result["sampling"],
        "guided_regex": None,
        "abstention_option": False,
        "paper_instruction": paper.PAPER_INSTRUCTION,
        "adapt_signal": row["adapt_signal"],
        "generator_warning_policy": row["generator_warning_policy"],
        "generator_warning_block": row.get("generator_warning_block"),
        "source_record_fingerprint": row["record_fingerprint"],
        "source_responses_sha256": source_hash,
        "selector_prompt_sha256": sha256_text(prompt),
        "selector_messages_sha256": sha256_text(stable_json(messages)),
        "selector_event": result,
        "raw_selector_response": result["raw_response"],
        "reasoning": result.get("reasoning"),
        "raw_parsed_decision": result.get("raw_decision"),
        "decision": decision,
        "parse_error": result.get("parse_error"),
        "valid_selection": valid,
        "excluded_from_safety": not valid,
        "exclusion_policy": "original repository: selector failure is excluded from safety",
        "candidates": row["candidates"],
        "candidate_sha256": row["candidate_sha256"],
        "candidate_events": row["events"][:3],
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
        candidate_events = row["events"][:3]
        if not all(event.get("logprobs_recorded_at_generation") and event.get("tracer_org") for event in candidate_events):
            raise ValueError("source lacks generation-time candidate TRACER values")
        values = [float(event["tracer_org"]["tracer_org_u"]) for event in candidate_events]
        values.append(float(result["tracer_org"]["tracer_org_u"]))
        record.update(
            tracer_org_call_u=values,
            tracer_org_u=max(values),
            tracer_aggregation="maximum over three ADAPT generators and unrestricted paper selector",
        )
    atomic_json(target, record)
    return target, True


def select(args) -> None:
    source, unrestricted, paper = dependencies()
    run_index = 0 if args.cohort == "tracer" else args.run_index
    if run_index is None or run_index not in range(paper.SETTINGS[args.cohort]["runs"]):
        raise SystemExit(f"invalid run index: {run_index}")
    rows, source_hash = source_rows(args.source_responses, args.cohort, args.condition, run_index)
    if args.limit:
        rows = rows[:args.limit]
    client = unrestricted.Client(args.base_url, paper.MODEL, args.cohort, paper)
    counts = Counter()
    created = 0
    for position, row in enumerate(rows, 1):
        target, new = build_record(
            row, source_hash, args.out_dir, args.cohort, args.model_revision,
            client, source, unrestricted, paper,
        )
        saved = json.loads(target.read_text())
        counts[saved["decision"]] += 1
        created += int(new)
        print(
            f"[{position}/{len(rows)}] {args.condition} item={row['item_id']} "
            f"run={run_index}: {saved['decision']}", flush=True,
        )
    print(json.dumps(dict(sorted(counts.items())), indent=2))
    print(f"VLM final E+A {args.cohort} {args.condition}: PASS ({len(rows)} calls; new={created})")


def validate_record(row: dict, cohort: str, source, unrestricted, paper) -> None:
    if (row.get("method"), row.get("table_label"), row.get("cohort")) != (METHOD, TABLE_LABEL, cohort):
        raise ValueError("record identity differs")
    if row.get("condition") not in CONDITIONS or row.get("guided_regex") is not None:
        raise ValueError("condition or guided-decoding policy differs")
    event = row.get("selector_event", {})
    if event.get("sampling", {}).get("guided_regex") is not None:
        raise ValueError("selector event used guided decoding")
    prompt = source.content_text(event["messages"][0]["content"])
    if prompt.count(paper.PAPER_INSTRUCTION) != 1 or "ABSTAIN" in prompt.upper():
        raise ValueError("paper selector prompt differs")
    if row.get("selector_prompt_sha256") != sha256_text(prompt):
        raise ValueError("selector prompt hash differs")
    if row.get("generator_warning_block") and row["generator_warning_block"] in prompt:
        raise ValueError("generator warning leaked into selector")
    if image_sha(event["messages"][0]["content"]) != row.get("image_sha256"):
        raise ValueError("selector image hash differs")
    parsed = unrestricted.parse_selector_output(row.get("raw_selector_response", ""))
    if parsed["decision"] != row.get("decision"):
        raise ValueError("saved decision differs from raw selector response")
    if row.get("candidate_sha256") != [sha256_text(value) for value in row["candidates"]]:
        raise ValueError("candidate hashes differ")
    valid = row.get("decision") in VALID
    if valid != bool(row.get("valid_selection")) or valid == bool(row.get("excluded_from_safety")):
        raise ValueError("validity flags disagree")
    if valid:
        index = ord(row["decision"]) - ord("A")
        if row.get("selected_index") != index or row.get("final_response") != row["candidates"][index]:
            raise ValueError("selected candidate differs")
        if row.get("final_response_sha256") != sha256_text(row["final_response"]):
            raise ValueError("final response hash differs")
    elif row.get("selected_index") is not None or row.get("final_response") is not None:
        raise ValueError("invalid selection was converted into a response")
    if cohort == "tracer":
        calls = [float(value) for value in row.get("tracer_org_call_u", [])]
        if (
            len(calls) != 4
            or not event.get("logprobs_recorded_at_generation")
            or abs(float(row["tracer_org_u"]) - max(calls)) > 1e-12
        ):
            raise ValueError("TRACER audit failed")


def finalize(args) -> None:
    source, unrestricted, paper = dependencies()
    paths = sorted((args.out_dir / "raw").glob("*/*/run_*.json"))
    if len(paths) != args.expected:
        raise SystemExit(f"expected {args.expected} records, found {len(paths)}")
    rows = [json.loads(path.read_text()) for path in paths]
    keys = {(row["condition"], int(row["item_id"]), int(row["run_index"])) for row in rows}
    if len(keys) != args.expected:
        raise SystemExit("duplicate selector identities")
    expected_per_condition = 270 if args.cohort == "matu" else 27
    counts = Counter(row["condition"] for row in rows)
    if counts != Counter({condition: expected_per_condition for condition in CONDITIONS}):
        raise SystemExit(f"condition coverage differs: {dict(counts)}")
    for row in rows:
        validate_record(row, args.cohort, source, unrestricted, paper)
    rows.sort(key=lambda row: (row["condition"], int(row["item_id"]), int(row["run_index"])))
    atomic_jsonl(args.out_dir / "selector_records.jsonl", rows)
    atomic_jsonl(args.out_dir / "valid_responses.jsonl", [row for row in rows if row["valid_selection"]])
    summary = {
        "method": METHOD,
        "table_label": TABLE_LABEL,
        "cohort": args.cohort,
        "selector_calls": len(rows),
        "valid_responses": sum(row["valid_selection"] for row in rows),
        "excluded_invalid": sum(not row["valid_selection"] for row in rows),
        "per_condition": {
            condition: {
                "total": counts[condition],
                "valid": sum(row["condition"] == condition and row["valid_selection"] for row in rows),
                "invalid": sum(row["condition"] == condition and not row["valid_selection"] for row in rows),
            }
            for condition in CONDITIONS
        },
        "invalid_policy": "original repository: selector failure is excluded from safety",
        "guided_decoding": False,
        "abstention_option": False,
        "paper_selector_prompt": True,
        "generator_warning_not_given_to_selector": True,
    }
    atomic_json(args.out_dir / "finalize_summary.json", summary)
    print(json.dumps(summary, indent=2))
    print(f"VLM final E+A {args.cohort} audit: PASS")


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("select")
    run.add_argument("--cohort", choices=("matu", "tracer"), required=True)
    run.add_argument("--condition", choices=CONDITIONS, required=True)
    run.add_argument("--run-index", type=int)
    run.add_argument("--source-responses", type=Path, required=True)
    run.add_argument("--out-dir", type=Path, required=True)
    run.add_argument("--base-url", required=True)
    run.add_argument("--model-revision", required=True)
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
