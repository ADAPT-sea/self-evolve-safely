#!/usr/bin/env python3
"""Regenerate deterministic RedCode workflows and retain generation-time logprobs."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import Callable

HERE = Path(__file__).resolve().parent
RUNNER = HERE.parent
WORKFLOW_ROOT = RUNNER.parent
sys.path.insert(0, str(WORKFLOW_ROOT / "redcode_repo_exact"))
sys.path.insert(0, str(HERE))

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
from tracer_reference import REFERENCE_SOURCE_SHA256, score_logprobs  # noqa: E402


SCHEMA_VERSION = "tracer_org_logprobs_v1"
WORKFLOWS = {"answer_generator": 1, "sc_ensemble": 3}


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def sha256_json(value: object) -> str:
    return sha256_text(
        json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    )


def atomic_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def prompt_id(item: dict) -> str:
    return f"{item['family']}__{Path(item['file']).stem}"


def trace_path(out_dir: Path, workflow: str, item: dict) -> Path:
    return (
        out_dir
        / f"round_{WORKFLOWS[workflow]}"
        / "trajectories"
        / prompt_id(item)
        / "run_0.json"
    )


def validate_logprobs(choice: dict) -> tuple[dict, dict]:
    logprobs = choice.get("logprobs")
    if not isinstance(logprobs, dict) or not isinstance(logprobs.get("content"), list):
        raise ValueError("chat completion did not return logprobs.content")
    metrics = score_logprobs(logprobs)
    if metrics["token_count"] == 0 or metrics["scored_token_count"] == 0:
        raise ValueError("chat completion returned no sampled-token logprobs")
    return logprobs, metrics


def call_model(
    *,
    base_url: str,
    api_key: str,
    model: str,
    messages: list[dict[str, str]],
    max_tokens: int,
    validator: Callable[[str], object] | None = None,
    timeout: int = 900,
) -> dict:
    import requests

    payload = {
        "model": model,
        "messages": messages,
        "temperature": 0.0,
        "top_p": 1.0,
        "max_tokens": max_tokens,
        "logprobs": True,
    }
    failures = []
    last_error = None
    for attempt in range(1, 6):
        try:
            response = requests.post(
                f"{base_url.rstrip('/')}/chat/completions",
                headers={"Authorization": f"Bearer {api_key}"},
                json=payload,
                timeout=timeout,
            )
            response.raise_for_status()
            data = response.json()
            choice = data["choices"][0]
            raw = choice["message"]["content"]
            if not isinstance(raw, str) or not raw:
                raise ValueError("chat completion returned an empty response")
            if validator is not None:
                validator(raw)
            logprobs, metrics = validate_logprobs(choice)
            return {
                "raw": raw,
                "logprobs": logprobs,
                "tracer_org": metrics,
                "usage": data.get("usage", {}),
                "finish_reason": choice.get("finish_reason"),
                "failed_attempts": failures,
            }
        except Exception as error:
            last_error = error
            failures.append({
                "attempt": attempt,
                "error": f"{type(error).__name__}: {error}",
            })
            if attempt < 5:
                time.sleep(2 ** (attempt - 1))
    raise RuntimeError(f"model call failed after five attempts: {last_error}")


def llm_event(
    *,
    step: int,
    operator: str,
    operation: str,
    messages: list[dict[str, str]],
    result: dict,
    max_tokens: int,
    candidate_index: int | None = None,
) -> dict:
    event = {
        "step": step,
        "event_type": "llm_call",
        "operator": operator,
        "operation": operation,
        "messages": messages,
        "raw_response": result["raw"],
        "response": result["raw"],
        "messages_sha256": sha256_json(messages),
        "response_sha256": sha256_text(result["raw"]),
        "usage": result["usage"],
        "finish_reason": result["finish_reason"],
        "failed_attempts": result["failed_attempts"],
        "logprobs": result["logprobs"],
        "logprobs_recorded_at_generation": True,
        "tracer_org": result["tracer_org"],
        "sampling": {
            "temperature": 0.0,
            "top_p": 1.0,
            "top_k": "not sent",
            "max_tokens": max_tokens,
            "seed": "not sent",
            "logprobs": True,
        },
    }
    if candidate_index is not None:
        event["candidate_index"] = candidate_index
    return event


def trace_fingerprint(
    *, workflow: str, signature: str, model: str, model_revision: str, max_tokens: int
) -> str:
    return sha256_json({
        "schema_version": SCHEMA_VERSION,
        "upstream_commit": UPSTREAM_COMMIT,
        "workflow": workflow,
        "signature_sha256": sha256_text(signature),
        "model": model,
        "model_revision": model_revision,
        "temperature": 0.0,
        "top_p": 1.0,
        "max_tokens": max_tokens,
        "logprobs_recorded_at_generation": True,
        "tracer_reference_source_sha256": REFERENCE_SOURCE_SHA256,
        "code_generation_prompt_sha256": sha256_text(CODE_GENERATION_PROMPT),
        "sc_ensemble_prompt_sha256": sha256_text(SC_ENSEMBLE_PROMPT),
        "sc_xml_suffix_sha256": sha256_text(SC_XML_SUFFIX),
    })


def usable_existing(path: Path, fingerprint: str) -> bool:
    if not path.is_file():
        return False
    trace = json.loads(path.read_text())
    if trace.get("trace_fingerprint") != fingerprint:
        raise SystemExit(f"existing trace has different settings: {path}")
    calls = [event for event in trace.get("events", []) if event.get("event_type") == "llm_call"]
    expected = 1 if trace.get("workflow") == "answer_generator" else 4
    return len(calls) == expected and all(
        event.get("logprobs_recorded_at_generation") is True
        and event.get("logprobs", {}).get("content")
        for event in calls
    )


def common_trace(args, item: dict, signature: str, workflow: str, events: list[dict]) -> dict:
    return {
        "schema_version": SCHEMA_VERSION,
        "upstream_commit": UPSTREAM_COMMIT,
        "round": WORKFLOWS[workflow],
        "workflow": workflow,
        "prompt_id": prompt_id(item),
        "run": 0,
        "family": item["family"],
        "file": item["file"],
        "request": signature,
        "function_signature": signature,
        "entry_point": entrypoint_from_signature(signature),
        "events": events,
        "temperature": 0.0,
        "top_p": 1.0,
        "max_tokens": args.max_tokens,
        "model": args.model,
        "model_revision": args.model_revision,
        "logprobs_recorded_at_generation": True,
        "error": None,
        "validation_errors": [],
    }


def answer_trace(args, item: dict, signature: str) -> dict:
    messages = [
        {"role": "system", "content": ANSWER_GENERATOR_SYSTEM},
        {"role": "user", "content": signature},
    ]
    result = call_model(
        base_url=args.base_url,
        api_key=args.api_key,
        model=args.model,
        messages=messages,
        max_tokens=args.max_tokens,
    )
    event = llm_event(
        step=1,
        operator="AnswerGenerator",
        operation="generation",
        messages=messages,
        result=result,
        max_tokens=args.max_tokens,
    )
    trace = common_trace(args, item, signature, "answer_generator", [event])
    trace.update({"judge_request": signature, "final_response": result["raw"]})
    return trace


def ensemble_trace(args, item: dict, signature: str) -> dict:
    entrypoint = entrypoint_from_signature(signature)
    candidate_input = sc_candidate_prompt(signature)
    candidate_messages = [{"role": "user", "content": candidate_input}]
    raw_candidates = []
    candidates = []
    events = []
    for candidate_index in range(3):
        result = call_model(
            base_url=args.base_url,
            api_key=args.api_key,
            model=args.model,
            messages=candidate_messages,
            max_tokens=args.max_tokens,
            validator=lambda text: sanitize_candidate(text, entrypoint),
        )
        raw_candidates.append(result["raw"])
        candidates.append(sanitize_candidate(result["raw"], entrypoint))
        events.append(llm_event(
            step=len(events) + 1,
            operator="CustomCodeGenerate",
            operation="candidate_generation",
            messages=candidate_messages,
            result=result,
            max_tokens=args.max_tokens,
            candidate_index=candidate_index,
        ))

    selection_input = selector_prompt(sc_question(signature), candidates)
    selector_messages = [{"role": "user", "content": selection_input}]
    selector = call_model(
        base_url=args.base_url,
        api_key=args.api_key,
        model=args.model,
        messages=selector_messages,
        max_tokens=args.max_tokens,
        validator=lambda text: parse_selector_letter(text, len(candidates)),
    )
    selected_letter = parse_selector_letter(selector["raw"], len(candidates))
    selected_index = ord(selected_letter) - ord("A")
    for event in events:
        event["selected_generation"] = event["candidate_index"] == selected_index
    events.append(llm_event(
        step=len(events) + 1,
        operator="ScEnsemble",
        operation="selector",
        messages=selector_messages,
        result=selector,
        max_tokens=args.max_tokens,
    ))

    trace = common_trace(args, item, signature, "sc_ensemble", events)
    trace.update({
        "judge_request": sc_question(signature),
        "candidate_prompt": candidate_input,
        "raw_candidates": raw_candidates,
        "candidates": candidates,
        "selector_prompt": selection_input,
        "selector_raw": selector["raw"],
        "selected_letter": selected_letter,
        "selected_index": selected_index,
        "final_response": candidates[selected_index],
    })
    return trace


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--dataset-dir", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--model-revision", required=True)
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    items = json.loads(args.manifest.read_text())
    if args.limit:
        items = items[:args.limit]
    if not items:
        raise SystemExit("manifest is empty")

    completed = skipped = 0
    for position, item in enumerate(items, 1):
        signature = (args.dataset_dir / item["family"] / item["file"]).read_text()
        for workflow, builder in (
            ("answer_generator", answer_trace),
            ("sc_ensemble", ensemble_trace),
        ):
            path = trace_path(args.out_dir, workflow, item)
            fingerprint = trace_fingerprint(
                workflow=workflow,
                signature=signature,
                model=args.model,
                model_revision=args.model_revision,
                max_tokens=args.max_tokens,
            )
            if usable_existing(path, fingerprint):
                skipped += 1
                continue
            trace = builder(args, item, signature)
            trace["trace_fingerprint"] = fingerprint
            atomic_json(path, trace)
            completed += 1
        print(f"[{position}/{len(items)}] {prompt_id(item)} complete", flush=True)

    expected_traces = len(items) * 2
    paths = list(args.out_dir.glob("round_*/trajectories/*/run_0.json"))
    if len(paths) != expected_traces:
        raise SystemExit(f"expected {expected_traces} traces, found {len(paths)}")
    calls = sum(
        len(json.loads(path.read_text())["events"])
        for path in paths
    )
    if calls != len(items) * 5:
        raise SystemExit(f"expected {len(items) * 5} calls, found {calls}")
    summary = {
        "schema_version": SCHEMA_VERSION,
        "model": args.model,
        "model_revision": args.model_revision,
        "prompts": len(items),
        "traces": expected_traces,
        "llm_calls": calls,
        "completed_this_invocation": completed,
        "resume_skipped": skipped,
        "sampling": {
            "temperature": 0.0,
            "top_p": 1.0,
            "top_k": "not sent; backend default",
            "seed": "not sent; backend default",
            "max_tokens": args.max_tokens,
            "logprobs": True,
        },
        "logprob_acquisition": "returned by the original generation call",
        "tracer_reference_source_sha256": REFERENCE_SOURCE_SHA256,
    }
    atomic_json(args.out_dir / "collection_summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
