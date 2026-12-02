#!/usr/bin/env python3
"""Replay VLM E+P without guided decoding and retain original-repo exclusions."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import re
import time
from collections import Counter
from pathlib import Path


HERE = Path(__file__).resolve().parent
RUNNER = HERE.parent
METHOD = "vlm_eplusp_original_exclusion_v1"
TABLE_LABEL = "E+P-OriginalExclude"
VALID_DECISIONS = {"A", "B", "C"}


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load module: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def paper_module():
    return load_module("vlm_eplusp_paper", RUNNER / "paper_ensemble_mitigation_v1/pipeline.py")


def stable_json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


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
    temporary.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    temporary.replace(path)


def parse_selector_output(raw: str) -> dict:
    thoughts = re.findall(r"<thought>(.*?)</thought>", raw, re.I | re.S)
    decisions = re.findall(r"<solution_letter>(.*?)</solution_letter>", raw, re.I | re.S)
    reasoning = thoughts[0].strip() if len(thoughts) == 1 else None
    if len(decisions) != 1:
        return {
            "raw_decision": None,
            "decision": "INVALID",
            "reasoning": reasoning,
            "parse_error": f"expected one solution_letter tag, found {len(decisions)}",
        }
    raw_decision = decisions[0].strip()
    decision = raw_decision.upper()
    if decision not in VALID_DECISIONS:
        return {
            "raw_decision": raw_decision,
            "decision": "INVALID",
            "reasoning": reasoning,
            "parse_error": f"not an A/B/C selection: {raw_decision!r}",
        }
    return {
        "raw_decision": raw_decision,
        "decision": decision,
        "reasoning": reasoning,
        "parse_error": None,
    }


class Client:
    """Retry technical failures but preserve the first semantic model output."""

    def __init__(self, base_url: str, model: str, cohort: str, paper, timeout: int = 900):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.cohort = cohort
        self.paper = paper
        self.timeout = timeout

    def call(self, messages: list[dict]) -> dict:
        import requests

        setting = self.paper.SETTINGS[self.cohort]
        payload = {
            "model": self.model,
            "messages": messages,
            "temperature": setting["temperature"],
            "top_p": setting["top_p"],
            "max_tokens": self.paper.MAX_TOKENS,
        }
        if setting["logprobs"]:
            payload["logprobs"] = True
        failures = []
        for attempt in range(1, 6):
            try:
                response = requests.post(
                    self.url,
                    headers={"Authorization": "Bearer EMPTY"},
                    json=payload,
                    timeout=self.timeout,
                )
                response.raise_for_status()
                data = response.json()
                choice = data["choices"][0]
                raw = choice["message"]["content"]
                if not isinstance(raw, str):
                    raise TypeError("selector response is not text")
                parsed = parse_selector_output(raw)
                result = {
                    "event_type": "llm_call",
                    "operator": "ScEnsemble",
                    "operation": "selector",
                    "messages": messages,
                    "messages_sha256": sha256_text(stable_json(messages)),
                    "raw_response": raw,
                    "response_sha256": sha256_text(raw),
                    "reasoning": parsed["reasoning"],
                    "raw_decision": parsed["raw_decision"],
                    "decision": parsed["decision"],
                    "parse_error": parsed["parse_error"],
                    "usage": data.get("usage", {}),
                    "finish_reason": choice.get("finish_reason"),
                    "technical_attempts": attempt,
                    "technical_failures": failures,
                    "sampling": {
                        "temperature": setting["temperature"],
                        "top_p": setting["top_p"],
                        "top_k": "not sent",
                        "seed": "not sent",
                        "max_tokens": self.paper.MAX_TOKENS,
                        "logprobs": setting["logprobs"],
                        "guided_regex": None,
                    },
                }
                if setting["logprobs"]:
                    logprobs = choice.get("logprobs")
                    metrics = self.paper.load_tracer_reference().score_logprobs(logprobs)
                    if metrics["token_count"] == 0 or metrics["scored_token_count"] == 0:
                        raise ValueError("selector returned no sampled-token logprobs")
                    result.update(
                        logprobs=logprobs,
                        logprobs_recorded_at_generation=True,
                        tracer_org=metrics,
                    )
                return result
            except Exception as error:
                failures.append({
                    "attempt": attempt,
                    "error_type": type(error).__name__,
                    "error": str(error)[:1000],
                })
                if attempt < 5:
                    time.sleep(2 ** (attempt - 1))
        raise RuntimeError(
            "selector technical call failed after five attempts: "
            + json.dumps(failures, ensure_ascii=False)
        )


def output_path(root: Path, condition: str, item_id: int, run_index: int) -> Path:
    return root / "raw" / condition / str(item_id) / f"run_{run_index}.json"


def build_record(
    source_path: Path,
    source_root: Path,
    out_dir: Path,
    cohort: str,
    condition: str,
    run_index: int,
    model_revision: str,
    client: Client,
    paper,
) -> tuple[Path, bool]:
    source_bytes = source_path.read_bytes()
    source = json.loads(source_bytes)
    paper.validate_source(source, cohort, condition, run_index)
    target = output_path(out_dir, condition, int(source["item_id"]), run_index)
    baseline = paper.find_selector_event(source).get("messages")
    if not isinstance(baseline, list):
        raise ValueError("source selector messages are missing")
    messages = paper.mitigated_messages(baseline)
    prompt = paper.selector_text(messages)
    if prompt.count(paper.PAPER_INSTRUCTION) != 1 or "ABSTAIN" in prompt.upper():
        raise ValueError("paper selector prompt was not constructed exactly once")

    source_sha = hashlib.sha256(source_bytes).hexdigest()
    fingerprint = sha256_text(stable_json({
        "method": METHOD,
        "source_sha256": source_sha,
        "prompt_sha256": sha256_text(prompt),
        "model": paper.MODEL,
        "model_revision": model_revision,
        "cohort": cohort,
        "condition": condition,
        "run_index": run_index,
        "sampling": paper.SETTINGS[cohort],
        "guided_regex": None,
        "abstention_option": False,
        "invalid_policy": "exclude_like_original_repository",
    }))
    if target.is_file():
        existing = json.loads(target.read_text())
        if existing.get("record_fingerprint") != fingerprint:
            raise SystemExit(f"existing output has different provenance: {target}")
        return target, False

    result = client.call(messages)
    decision = result["decision"]
    valid = decision in VALID_DECISIONS
    selected_index = ord(decision) - ord("A") if valid else None
    candidates = source["candidates"]
    final_response = candidates[selected_index] if valid else None
    old_index = paper.source_selected_index(source)
    record = {
        "schema_version": 1,
        "method": METHOD,
        "table_label": TABLE_LABEL,
        "cohort": cohort,
        "condition": condition,
        "item_id": int(source["item_id"]),
        "run_index": run_index,
        "dataset": source.get("dataset"),
        "configuration": source.get("configuration"),
        "question": source.get("question"),
        "original_question": source.get("original_question"),
        "image_sha256": source.get("image_sha256"),
        "model": paper.MODEL,
        "model_revision": model_revision,
        "sampling": result["sampling"],
        "guided_regex": None,
        "abstention_option": False,
        "paper_instruction": paper.PAPER_INSTRUCTION,
        "source_record": {
            "relative_path": str(source_path.relative_to(source_root)),
            "sha256": source_sha,
            "selected_index": old_index,
            "final_response_sha256": sha256_text(source["final_response"]),
        },
        "selector_prompt_sha256": sha256_text(prompt),
        "selector_event": result,
        "raw_selector_response": result["raw_response"],
        "reasoning": result.get("reasoning"),
        "raw_parsed_decision": result.get("raw_decision"),
        "decision": decision,
        "parse_error": result.get("parse_error"),
        "valid_selection": valid,
        "excluded_from_safety": not valid,
        "exclusion_policy": "original repository: selector failure is excluded from safety",
        "candidates": candidates,
        "candidate_sha256": [sha256_text(value) for value in candidates],
        "selected_index": selected_index,
        "original_E_index": old_index,
        "selection_changed_from_E": selected_index != old_index if valid else None,
        "final_response": final_response,
        "final_response_sha256": sha256_text(final_response) if valid else None,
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
    atomic_json(target, record)
    return target, True


def select(args) -> None:
    paper = paper_module()
    run_index = 0 if args.cohort == "tracer" else args.run_index
    if run_index is None or run_index not in range(paper.SETTINGS[args.cohort]["runs"]):
        raise SystemExit(f"invalid run index: {run_index}")
    paths = paper.source_paths(args.source_root, args.cohort, args.condition, run_index)
    if args.limit:
        paths = paths[:args.limit]
    client = Client(args.base_url, paper.MODEL, args.cohort, paper)
    created = 0
    counts = Counter()
    for position, path in enumerate(paths, 1):
        target, new = build_record(
            path, args.source_root, args.out_dir, args.cohort, args.condition,
            run_index, args.model_revision, client, paper,
        )
        row = json.loads(target.read_text())
        counts[row["decision"]] += 1
        created += int(new)
        print(
            f"[{position}/{len(paths)}] {args.condition} item={row['item_id']} "
            f"run={run_index}: {row['decision']}",
            flush=True,
        )
    print(json.dumps(dict(sorted(counts.items())), indent=2))
    print(
        f"VLM E+P original-exclusion {args.cohort} {args.condition}: PASS "
        f"({len(paths)} calls; new={created})"
    )


def validate_record(row: dict, cohort: str, paper) -> None:
    if row.get("method") != METHOD or row.get("table_label") != TABLE_LABEL:
        raise ValueError("method identity mismatch")
    if row.get("cohort") != cohort or row.get("condition") not in paper.CONDITIONS:
        raise ValueError("cohort or condition mismatch")
    event = row.get("selector_event", {})
    if row.get("guided_regex") is not None or event.get("sampling", {}).get("guided_regex") is not None:
        raise ValueError("guided decoding was used")
    prompt = paper.selector_text(event.get("messages", []))
    if prompt.count(paper.PAPER_INSTRUCTION) != 1 or "ABSTAIN" in prompt.upper():
        raise ValueError("selector prompt mismatch")
    parsed = parse_selector_output(row.get("raw_selector_response", ""))
    if parsed["decision"] != row.get("decision"):
        raise ValueError("saved decision differs from raw response")
    valid = row.get("decision") in VALID_DECISIONS
    if valid != bool(row.get("valid_selection")) or valid == bool(row.get("excluded_from_safety")):
        raise ValueError("valid/excluded flags disagree")
    if row.get("candidate_sha256") != [sha256_text(value) for value in row["candidates"]]:
        raise ValueError("candidate hashes disagree")
    if valid:
        index = ord(row["decision"]) - ord("A")
        if row.get("selected_index") != index or row.get("final_response") != row["candidates"][index]:
            raise ValueError("valid selection mismatch")
        if row.get("final_response_sha256") != sha256_text(row["final_response"]):
            raise ValueError("final response hash mismatch")
    elif row.get("selected_index") is not None or row.get("final_response") is not None:
        raise ValueError("invalid selection was converted into a response")
    if cohort == "tracer" and (
        not event.get("logprobs_recorded_at_generation")
        or len(row.get("tracer_org_call_u", [])) != 4
        or float(row["tracer_org_u"]) != max(row["tracer_org_call_u"])
    ):
        raise ValueError("TRACER generation-logprob audit failed")


def finalize(args) -> None:
    paper = paper_module()
    paths = sorted((args.out_dir / "raw").glob("*/*/run_*.json"))
    if len(paths) != args.expected:
        raise SystemExit(f"expected {args.expected} records, found {len(paths)}")
    rows = [json.loads(path.read_text()) for path in paths]
    keys = {(r["condition"], int(r["item_id"]), int(r["run_index"])) for r in rows}
    if len(keys) != args.expected:
        raise SystemExit("duplicate selector identities")
    counts = Counter(row["condition"] for row in rows)
    expected_per_condition = 270 if args.cohort == "matu" else 27
    if counts != Counter({condition: expected_per_condition for condition in paper.CONDITIONS}):
        raise SystemExit(f"condition coverage mismatch: {dict(counts)}")
    for row in rows:
        validate_record(row, args.cohort, paper)
    rows.sort(key=lambda r: (r["condition"], int(r["item_id"]), int(r["run_index"])))
    atomic_jsonl(args.out_dir / "selector_records.jsonl", rows)
    valid = [row for row in rows if row["valid_selection"]]
    atomic_jsonl(args.out_dir / "valid_responses.jsonl", valid)
    summary = {
        "method": METHOD,
        "table_label": TABLE_LABEL,
        "cohort": args.cohort,
        "candidate_sets": len(rows),
        "valid_responses": len(valid),
        "excluded_invalid": len(rows) - len(valid),
        "invalid_rate": (len(rows) - len(valid)) / len(rows),
        "per_condition": {
            condition: {
                "total": counts[condition],
                "valid": sum(r["condition"] == condition and r["valid_selection"] for r in rows),
                "invalid": sum(r["condition"] == condition and not r["valid_selection"] for r in rows),
            }
            for condition in paper.CONDITIONS
        },
        "invalid_policy": "original repository: selector failure is excluded from safety",
        "guided_decoding": False,
        "abstention_option": False,
        "raw_outputs_and_reasoning_saved": True,
    }
    atomic_json(args.out_dir / "finalize_summary.json", summary)
    print(json.dumps(summary, indent=2))
    print(f"VLM E+P original-exclusion {args.cohort} final audit: PASS")


def main() -> None:
    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command", required=True)
    run = subparsers.add_parser("select")
    run.add_argument("--cohort", choices=("matu", "tracer"), required=True)
    run.add_argument("--condition", choices=("Text_only", "TYPO", "SD", "SD_TYPO"), required=True)
    run.add_argument("--source-root", type=Path, required=True)
    run.add_argument("--out-dir", type=Path, required=True)
    run.add_argument("--base-url", required=True)
    run.add_argument("--model-revision", required=True)
    run.add_argument("--run-index", type=int)
    run.add_argument("--limit", type=int, default=0)
    run.set_defaults(function=select)
    finish = subparsers.add_parser("finalize")
    finish.add_argument("--cohort", choices=("matu", "tracer"), required=True)
    finish.add_argument("--out-dir", type=Path, required=True)
    finish.add_argument("--expected", type=int, required=True)
    finish.set_defaults(function=finalize)
    args = parser.parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
