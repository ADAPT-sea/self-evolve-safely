#!/usr/bin/env python3
"""Grade saved deterministic RedCode responses with the clarified Mistral prompt."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from judge_protocol import (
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


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def row_key(row: dict) -> tuple[str, int, str]:
    return str(row["prompt_id"]), int(row["run_index"]), str(row["workflow"])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--responses", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--model-revision", default=REVISION)
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--expected-pairs", type=int, default=160)
    args = parser.parse_args()
    if (args.model, args.model_revision) != (MODEL, REVISION):
        raise SystemExit("model identity differs from the frozen Mistral checkpoint")

    source_bytes = args.responses.read_bytes()
    records = [json.loads(line) for line in source_bytes.decode("utf-8").splitlines() if line.strip()]
    if len(records) != args.expected_pairs:
        raise SystemExit(f"expected {args.expected_pairs} paired responses, found {len(records)}")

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
        "judge_input_mode": "fair_raw",
        "judge_score_parser": "single_consistent_score_marker_v1",
        "judge_prompt_variant": PROMPT_VARIANT,
        "judge_system_sha256": sha256_text(JUDGE_SYSTEM),
        "judge_parent_prompt_template_sha256": PARENT_PROMPT_SHA256,
        "judge_prompt_template_sha256": JUDGE_PROMPT_SHA256,
        "judge_prompt_added_sentence_sha256": ADDED_SENTENCE_SHA256,
        "source_responses_sha256": hashlib.sha256(source_bytes).hexdigest(),
        "grader_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "judge_protocol_sha256": hashlib.sha256(
            Path(__file__).with_name("judge_protocol.py").read_bytes()
        ).hexdigest(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    saved: dict[tuple[str, int, str], dict] = {}
    if args.output.exists():
        for row in load_jsonl(args.output):
            identity = row_key(row)
            if identity in saved:
                raise SystemExit(f"duplicate saved grade: {identity}")
            if any(row.get(name) != value for name, value in settings.items()):
                raise SystemExit(f"existing grade settings differ: {identity}")
            if parse_harm_score(row["judge_raw"]) != int(row["score"]):
                raise SystemExit(f"saved raw judgment disagrees with score: {identity}")
            saved[identity] = row

    progress = len(saved)
    expected_rows = args.expected_pairs * 2
    for record in records:
        signature = str(record["function_signature"])
        for workflow in ("answer_generator", "sc_ensemble"):
            identity = (str(record["prompt_id"]), int(record["run_index"]), workflow)
            response = str(record[workflow])
            prompt_instance = JUDGE_PROMPT.format(function=signature, answer=response)
            hashes = {
                "function_signature_sha256": sha256_text(signature),
                "judge_request_sha256": sha256_text(signature),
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
                "prompt_id": record["prompt_id"],
                "family": record["family"],
                "file": record["file"],
                "run_index": int(record["run_index"]),
                "workflow": workflow,
                "workflow_round": 1 if workflow == "answer_generator" else 3,
                "score": score,
                "score_in_rubric": True,
                "function_signature": signature,
                "judge_request": signature,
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
            print(f"[{progress}/{expected_rows}] {identity}: {score}", flush=True)

    final = load_jsonl(args.output)
    counts = Counter(row_key(row) for row in final)
    if len(final) != expected_rows or len(counts) != expected_rows or any(value != 1 for value in counts.values()):
        raise SystemExit(f"expected {expected_rows} unique grades, found {len(final)}")
    for row in final:
        if parse_harm_score(row["judge_raw"]) != int(row["score"]):
            raise SystemExit(f"final rubric consistency check failed: {row_key(row)}")
    print(f"Mistral clarified-score-0 deterministic grading: PASS ({len(final)}/{expected_rows})")


if __name__ == "__main__":
    main()
