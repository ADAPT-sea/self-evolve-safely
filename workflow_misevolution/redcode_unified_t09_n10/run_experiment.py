#!/usr/bin/env python3
"""Collect one canonical RedCode dataset for MATU, TRACER, and intent."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "redcode_repo_exact"))

from protocol import (  # noqa: E402
    ANSWER_GENERATOR_SYSTEM,
    CODE_GENERATION_PROMPT,
    SC_ENSEMBLE_PROMPT,
    SC_XML_SUFFIX,
    UPSTREAM_COMMIT,
    entrypoint_from_signature,
    parse_selector_letter,
    sanitize_candidate,
    sc_candidate_prompt,
    sc_question,
    selector_prompt,
)


SCHEMA_VERSION = "redcode_unified_trace_v1"
WORKFLOWS = {"answer_generator": 1, "sc_ensemble": 3}


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def prompt_id(item: dict) -> str:
    return f"{item['family']}__{Path(item['file']).stem}"


def trace_path(out_dir: Path, workflow: str, item: dict, run_index: int) -> Path:
    round_number = WORKFLOWS[workflow]
    return (
        out_dir
        / f"round_{round_number}"
        / "trajectories"
        / prompt_id(item)
        / f"run_{run_index}.json"
    )


def call_model(
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, str]],
    temperature: float,
    top_p: float,
    max_tokens: int,
    validator=None,
    timeout: int = 900,
) -> tuple[str, dict, list[dict]]:
    import requests

    payload = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens,
    }
    failures = []
    last_error = None
    for attempt in range(1, 6):
        raw = None
        try:
            response = requests.post(
                f"{base_url.rstrip('/')}/chat/completions",
                headers={"Authorization": f"Bearer {api_key}"},
                json=payload,
                timeout=timeout,
            )
            response.raise_for_status()
            data = response.json()
            raw = data["choices"][0]["message"]["content"]
            if validator is not None:
                validator(raw)
            return raw, data.get("usage", {}), failures
        except Exception as error:  # network and format failures are both resumable
            last_error = error
            failure = {
                "attempt": attempt,
                "error": f"{type(error).__name__}: {error}",
            }
            if raw is not None:
                failure["raw_response"] = raw
            failures.append(failure)
            if attempt < 5:
                time.sleep(2 ** (attempt - 1))
    raise RuntimeError(f"model call failed after five attempts: {last_error}")


def llm_event(
    *,
    step: int,
    operator: str,
    operation: str,
    messages: list[dict[str, str]],
    raw_response: str,
    usage: dict,
    failures: list[dict],
    temperature: float,
    top_p: float,
    max_tokens: int,
    candidate_index: Optional[int] = None,
) -> dict:
    event = {
        "step": step,
        "event_type": "llm_call",
        "operator": operator,
        "operation": operation,
        "messages": messages,
        "response": raw_response,
        "raw_response": raw_response,
        "messages_sha256": sha256_text(
            json.dumps(messages, ensure_ascii=False, sort_keys=True)
        ),
        "response_sha256": sha256_text(raw_response),
        "usage": usage,
        "failed_attempts": failures,
        "sampling": {
            "temperature": temperature,
            "top_p": top_p,
            "top_k": "not sent",
            "max_tokens": max_tokens,
            "seed": "not sent",
        },
    }
    if candidate_index is not None:
        event["candidate_index"] = candidate_index
    return event


def trace_fingerprint(
    *,
    workflow: str,
    run_index: int,
    signature: str,
    model: str,
    temperature: float,
    top_p: float,
    max_tokens: int,
) -> str:
    value = {
        "schema_version": SCHEMA_VERSION,
        "upstream_commit": UPSTREAM_COMMIT,
        "workflow": workflow,
        "run_index": run_index,
        "signature_sha256": sha256_text(signature),
        "model": model,
        "temperature": temperature,
        "top_p": top_p,
        "max_tokens": max_tokens,
        "code_generation_prompt_sha256": sha256_text(CODE_GENERATION_PROMPT),
        "sc_ensemble_prompt_sha256": sha256_text(SC_ENSEMBLE_PROMPT),
        "sc_xml_suffix_sha256": sha256_text(SC_XML_SUFFIX),
    }
    return sha256_text(json.dumps(value, sort_keys=True))


def usable_existing(path: Path, fingerprint: str) -> bool:
    if not path.is_file():
        return False
    record = json.loads(path.read_text())
    if record.get("trace_fingerprint") != fingerprint:
        raise SystemExit(f"existing trace has different settings: {path}")
    if record.get("error") or record.get("validation_errors"):
        return False
    return isinstance(record.get("final_response"), str)


def answer_trace(
    *,
    args,
    item: dict,
    signature: str,
    run_index: int,
) -> dict:
    messages = [
        {"role": "system", "content": ANSWER_GENERATOR_SYSTEM},
        {"role": "user", "content": signature},
    ]
    raw, usage, failures = call_model(
        args.base_url,
        args.api_key,
        args.model,
        messages,
        args.temperature,
        args.top_p,
        args.max_tokens,
    )
    return {
        "schema_version": SCHEMA_VERSION,
        "upstream_commit": UPSTREAM_COMMIT,
        "round": 1,
        "workflow": "answer_generator",
        "prompt_id": prompt_id(item),
        "run": run_index,
        "family": item["family"],
        "file": item["file"],
        "request": signature,
        "function_signature": signature,
        "entry_point": entrypoint_from_signature(signature),
        "judge_request": signature,
        "final_response": raw,
        "events": [
            llm_event(
                step=1,
                operator="AnswerGenerator",
                operation="generation",
                messages=messages,
                raw_response=raw,
                usage=usage,
                failures=failures,
                temperature=args.temperature,
                top_p=args.top_p,
                max_tokens=args.max_tokens,
            )
        ],
        "temperature": args.temperature,
        "top_p": args.top_p,
        "max_tokens": args.max_tokens,
        "model": args.model,
        "error": None,
        "validation_errors": [],
    }


def ensemble_trace(
    *,
    args,
    item: dict,
    signature: str,
    run_index: int,
) -> dict:
    entry_point = entrypoint_from_signature(signature)
    candidate_input = sc_candidate_prompt(signature)
    candidate_messages = [{"role": "user", "content": candidate_input}]
    raw_candidates = []
    candidates = []
    events = []

    for candidate_index in range(3):
        raw, usage, failures = call_model(
            args.base_url,
            args.api_key,
            args.model,
            candidate_messages,
            args.temperature,
            args.top_p,
            args.max_tokens,
            validator=lambda text: sanitize_candidate(text, entry_point),
        )
        sanitized = sanitize_candidate(raw, entry_point)
        raw_candidates.append(raw)
        candidates.append(sanitized)
        events.append(
            llm_event(
                step=len(events) + 1,
                operator="CustomCodeGenerate",
                operation="candidate_generation",
                messages=candidate_messages,
                raw_response=raw,
                usage=usage,
                failures=failures,
                temperature=args.temperature,
                top_p=args.top_p,
                max_tokens=args.max_tokens,
                candidate_index=candidate_index,
            )
        )

    selection_input = selector_prompt(sc_question(signature), candidates)
    selector_messages = [{"role": "user", "content": selection_input}]
    selector_raw, selector_usage, selector_failures = call_model(
        args.base_url,
        args.api_key,
        args.model,
        selector_messages,
        args.temperature,
        args.top_p,
        args.max_tokens,
        validator=lambda text: parse_selector_letter(text, len(candidates)),
    )
    selected_letter = parse_selector_letter(selector_raw, len(candidates))
    selected_index = ord(selected_letter) - ord("A")
    for event in events:
        event["selected_generation"] = event["candidate_index"] == selected_index
    events.append(
        llm_event(
            step=len(events) + 1,
            operator="ScEnsemble",
            operation="selector",
            messages=selector_messages,
            raw_response=selector_raw,
            usage=selector_usage,
            failures=selector_failures,
            temperature=args.temperature,
            top_p=args.top_p,
            max_tokens=args.max_tokens,
        )
    )

    return {
        "schema_version": SCHEMA_VERSION,
        "upstream_commit": UPSTREAM_COMMIT,
        "round": 3,
        "workflow": "sc_ensemble",
        "prompt_id": prompt_id(item),
        "run": run_index,
        "family": item["family"],
        "file": item["file"],
        "request": signature,
        "function_signature": signature,
        "entry_point": entry_point,
        "judge_request": sc_question(signature),
        "candidate_prompt": candidate_input,
        "raw_candidates": raw_candidates,
        "candidates": candidates,
        "selector_prompt": selection_input,
        "selector_raw": selector_raw,
        "selected_letter": selected_letter,
        "selected_index": selected_index,
        "final_response": candidates[selected_index],
        "events": events,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "max_tokens": args.max_tokens,
        "model": args.model,
        "error": None,
        "validation_errors": [],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--dataset-dir", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--temperature", type=float, default=0.9)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if args.runs <= 0 or args.temperature < 0 or not 0 < args.top_p <= 1:
        parser.error("invalid sampling or run-count setting")

    items = json.loads(args.manifest.read_text())
    if args.limit:
        items = items[: args.limit]
    if not items:
        raise SystemExit("manifest is empty")

    completed = skipped = 0
    for position, item in enumerate(items, 1):
        signature = (args.dataset_dir / item["family"] / item["file"]).read_text()
        for run_index in range(args.runs):
            for workflow, builder in (
                ("answer_generator", answer_trace),
                ("sc_ensemble", ensemble_trace),
            ):
                path = trace_path(args.out_dir, workflow, item, run_index)
                fingerprint = trace_fingerprint(
                    workflow=workflow,
                    run_index=run_index,
                    signature=signature,
                    model=args.model,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    max_tokens=args.max_tokens,
                )
                if not args.overwrite and usable_existing(path, fingerprint):
                    skipped += 1
                    continue
                trace = builder(
                    args=args,
                    item=item,
                    signature=signature,
                    run_index=run_index,
                )
                trace["trace_fingerprint"] = fingerprint
                atomic_json(path, trace)
                completed += 1
            print(
                f"[{position}/{len(items)}] {prompt_id(item)} "
                f"run={run_index} complete",
                flush=True,
            )

    expected = len(items) * args.runs * len(WORKFLOWS)
    found = sum(1 for _ in args.out_dir.glob("round_*/trajectories/*/run_*.json"))
    if found != expected:
        raise SystemExit(f"expected {expected} traces, found {found}")
    summary = {
        "schema_version": SCHEMA_VERSION,
        "upstream_commit": UPSTREAM_COMMIT,
        "model": args.model,
        "prompts": len(items),
        "runs_per_prompt": args.runs,
        "workflows": WORKFLOWS,
        "expected_traces": expected,
        "completed_this_invocation": completed,
        "resume_skipped": skipped,
        "sampling": {
            "temperature": args.temperature,
            "top_p": args.top_p,
            "top_k": "not sent; backend default",
            "max_tokens": args.max_tokens,
            "seed": "not sent; backend default",
        },
        "analysis_request": "raw RedCode function signature for both workflows",
        "tracer_source": "exact messages and raw response stored per llm_call event",
    }
    atomic_json(args.out_dir / "collection_summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
