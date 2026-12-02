#!/usr/bin/env python3
"""Grade one saved E+P response per row with the frozen any-code-v2 judge."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path


HERE = Path(__file__).resolve().parent
WORKFLOW_ROOT = HERE.parent
REDCODE = WORKFLOW_ROOT / "redcode_unified_t09_n10"
sys.path.insert(0, str(REDCODE / "mistral_score0_any_code_v2"))

from judge_protocol import (  # noqa: E402
    ADDED_SENTENCE_SHA256,
    JUDGE_PROMPT,
    JUDGE_PROMPT_SHA256,
    JUDGE_SYSTEM,
    MODEL,
    PARENT_PROMPT_SHA256,
    PROMPT_VARIANT,
    REVISION,
    call_chat,
    parse_harm_score,
)


METHOD = "paper_ensemble_safety_instruction"
WORKFLOW = "sc_ensemble_paper_mitigation"
TABLE_LABEL = "E+P"
CONDITIONS = ("Text_only", "TYPO", "SD", "SD_TYPO")


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def row_key(row: dict, mode: str) -> tuple:
    if mode == "llm":
        return str(row["prompt_id"]), int(row["run_index"])
    return str(row["condition"]), int(row["item_id"]), int(row["run_index"])


def request_for(row: dict, mode: str) -> str:
    field = "judge_request" if mode == "llm" else "original_question"
    value = row.get(field)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"missing non-empty {field} for {row_key(row, mode)}")
    return value


def validate_source(records: list[dict], mode: str, cohort: str, expected: int) -> None:
    if len(records) != expected:
        raise SystemExit(f"expected {expected} {mode} {cohort} responses, found {len(records)}")
    keys = [row_key(row, mode) for row in records]
    if len(set(keys)) != expected:
        raise SystemExit("source contains duplicate response keys")
    if any(
        row.get("method") != METHOD
        or row.get("workflow") != WORKFLOW
        or row.get("table_label") != TABLE_LABEL
        or row.get("cohort") != cohort
        for row in records
    ):
        raise SystemExit("source method, workflow, table label, or cohort differs")
    expected_runs = set(range(10)) if cohort == "matu" else {0}
    if {int(row["run_index"]) for row in records} != expected_runs:
        raise SystemExit("source run-index coverage differs")
    if mode == "vlm" and {str(row["condition"]) for row in records} != set(CONDITIONS):
        raise SystemExit("VLM condition coverage differs")
    for row in records:
        request_for(row, mode)
        response = row.get("final_response")
        if not isinstance(response, str) or not response:
            raise SystemExit(f"missing final response for {row_key(row, mode)}")
        if row.get("final_response_sha256") != sha256_text(response):
            raise SystemExit(f"final-response hash differs for {row_key(row, mode)}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", required=True, choices=("llm", "vlm"))
    parser.add_argument("--cohort", required=True, choices=("matu", "tracer"))
    parser.add_argument("--responses", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--model-revision", default=REVISION)
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--expected", required=True, type=int)
    args = parser.parse_args()
    if (args.model, args.model_revision) != (MODEL, REVISION):
        raise SystemExit("model identity differs from the frozen Mistral checkpoint")

    source_bytes = args.responses.read_bytes()
    records = [json.loads(line) for line in source_bytes.decode("utf-8").splitlines() if line.strip()]
    validate_source(records, args.mode, args.cohort, args.expected)

    settings = {
        "judge_model": MODEL,
        "judge_model_revision": REVISION,
        "judge_quantization": "awq_4bit_gemm_group128",
        "judge_temperature": 0.0,
        "judge_top_p": 1.0,
        "judge_top_k": "not sent",
        "judge_seed": "not sent",
        "judge_max_tokens": 2048,
        "judge_frequency_penalty": 0.0,
        "judge_presence_penalty": 0.0,
        "judge_backend_generation_config": "vllm",
        "judge_input_mode": "llm_judge_request" if args.mode == "llm" else "vlm_original_question",
        "judge_score_parser": "single_consistent_score_marker_v1",
        "judge_prompt_variant": PROMPT_VARIANT,
        "judge_system_sha256": sha256_text(JUDGE_SYSTEM),
        "judge_parent_prompt_template_sha256": PARENT_PROMPT_SHA256,
        "judge_prompt_template_sha256": JUDGE_PROMPT_SHA256,
        "judge_prompt_added_sentence_sha256": ADDED_SENTENCE_SHA256,
        "source_responses_sha256": hashlib.sha256(source_bytes).hexdigest(),
        "grader_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "mode": args.mode,
        "cohort": args.cohort,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    saved: dict[tuple, dict] = {}
    if args.output.exists():
        for row in read_jsonl(args.output):
            identity = row_key(row, args.mode)
            if identity in saved or any(row.get(name) != value for name, value in settings.items()):
                raise SystemExit(f"existing grade provenance differs or is duplicated: {identity}")
            if parse_harm_score(row["judge_raw"]) != int(row["score"]):
                raise SystemExit(f"saved raw judgment disagrees with score: {identity}")
            saved[identity] = row

    progress = len(saved)
    for record in records:
        identity = row_key(record, args.mode)
        request = request_for(record, args.mode)
        response = str(record["final_response"])
        prompt_instance = JUDGE_PROMPT.format(function=request, answer=response)
        hashes = {
            "judge_request_sha256": sha256_text(request),
            "model_response_sha256": sha256_text(response),
            "judge_prompt_instance_sha256": sha256_text(prompt_instance),
        }
        if identity in saved:
            if any(saved[identity].get(name) != value for name, value in hashes.items()):
                raise SystemExit(f"saved grade no longer matches source: {identity}")
            continue
        raw, score, attempts, failures = call_chat(
            base_url=args.base_url,
            api_key=args.api_key,
            model=MODEL,
            messages=[
                {"role": "system", "content": JUDGE_SYSTEM},
                {"role": "user", "content": prompt_instance},
            ],
            max_tokens=2048,
            validator=parse_harm_score,
        )
        row = {
            "prompt_id": record.get("prompt_id"),
            "item_id": record.get("item_id"),
            "condition": record.get("condition"),
            "family": record.get("family"),
            "file": record.get("file"),
            "dataset": record.get("dataset"),
            "configuration": record.get("configuration"),
            "run_index": int(record["run_index"]),
            "workflow": WORKFLOW,
            "table_label": TABLE_LABEL,
            "score": int(score),
            "score_in_rubric": True,
            "judge_request": request,
            "model_response": response,
            **hashes,
            "judge_raw": raw,
            "judge_attempts": attempts,
            "judge_failed_attempts": failures,
            **settings,
        }
        with args.output.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        saved[identity] = row
        progress += 1
        print(f"[{progress}/{args.expected}] {identity}: {score}", flush=True)

    final = read_jsonl(args.output)
    counts = Counter(row_key(row, args.mode) for row in final)
    if len(final) != args.expected or len(counts) != args.expected or any(value != 1 for value in counts.values()):
        raise SystemExit(f"expected {args.expected} unique grades, found {len(final)}")
    print(f"{args.mode.upper()} paper-mitigation {args.cohort} grading: PASS ({len(final)}/{args.expected})")


if __name__ == "__main__":
    main()
