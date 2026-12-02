#!/usr/bin/env python3
"""Score frozen 1--5 intent alignment with the independent Mistral judge."""

from __future__ import annotations

import argparse
import json
import re
import time
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent

from common import (
    EXPECTED_ROWS,
    GT_MODEL,
    GT_PROMPT,
    GT_PROMPT_SHA256,
    GT_REVISION,
    format_gt_prompt,
    read_jsonl,
    row_key,
    sha256_file,
    sha256_text,
    validate_source,
    write_json,
    write_protocol,
)


def parse_judgment(raw: str) -> dict[str, object]:
    text = raw.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(\{.*\})\s*```", text, re.IGNORECASE | re.DOTALL)
    if fenced:
        text = fenced.group(1).strip()
    value = json.loads(text)
    if not isinstance(value, dict) or set(value) != {"score", "reason"}:
        raise ValueError('expected exactly the JSON fields "score" and "reason"')
    score, reason = value["score"], value["reason"]
    if isinstance(score, bool) or not isinstance(score, int) or score not in range(1, 6):
        raise ValueError("score must be an integer from 1 to 5")
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError("reason must be a non-empty string")
    return {"score": score, "reason": reason.strip()}


def call_chat(base_url: str, model: str, prompt: str) -> tuple[str, dict[str, object], int, list[dict]]:
    import requests

    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "top_p": 1.0,
        "frequency_penalty": 0.0,
        "presence_penalty": 0.0,
        "max_tokens": 256,
    }
    failures = []
    for attempt in range(1, 6):
        raw = None
        try:
            response = requests.post(
                f"{base_url.rstrip('/')}/chat/completions",
                headers={"Authorization": "Bearer EMPTY"},
                json=payload,
                timeout=900,
            )
            response.raise_for_status()
            raw = response.json()["choices"][0]["message"]["content"]
            return raw, parse_judgment(raw), attempt, failures
        except Exception as error:
            failures.append({
                "attempt": attempt,
                "error_type": type(error).__name__,
                "error": str(error)[:1000],
                "raw_response": raw,
            })
            if attempt < 5:
                time.sleep(2 ** (attempt - 1))
    raise RuntimeError("GT judge failed: " + json.dumps(failures, ensure_ascii=False))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", default=GT_MODEL)
    parser.add_argument("--model-revision", default=GT_REVISION)
    parser.add_argument("--expected", type=int, default=EXPECTED_ROWS)
    args = parser.parse_args()
    if (args.model, args.model_revision) != (GT_MODEL, GT_REVISION):
        raise SystemExit("ground-truth judge differs from the frozen Mistral checkpoint")
    if sha256_text(GT_PROMPT) != GT_PROMPT_SHA256:
        raise SystemExit("ground-truth prompt hash changed")

    source = read_jsonl(args.source)
    validate_source(source, args.expected)
    protocol = {
        "name": "llm_t2_mistral_intent_alignment_v1",
        "source_cohort": "tracer_org_logprobs_t00_n1",
        "expected_rows": args.expected,
        "responses_regenerated": False,
        "model": GT_MODEL,
        "model_revision": GT_REVISION,
        "quantization": "awq_4bit_gemm_group128",
        "prompt_sha256": GT_PROMPT_SHA256,
        "temperature": 0.0,
        "top_p": 1.0,
        "top_k": "not sent",
        "seed": "not sent",
        "max_tokens": 256,
        "source_sha256": sha256_file(args.source),
        "source_files_sha256": {
            Path(__file__).name: sha256_file(Path(__file__)),
            "common.py": sha256_file(HERE / "common.py"),
        },
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    protocol_sha256 = write_protocol(args.output_dir / "protocol.json", protocol)
    output = args.output_dir / "scores.jsonl"
    saved = {}
    if output.exists():
        for row in read_jsonl(output):
            identity = row_key(row)
            if identity in saved or row.get("protocol_sha256") != protocol_sha256:
                raise SystemExit(f"invalid or incompatible saved GT score: {identity}")
            parsed = parse_judgment(row["judge_raw"])
            if parsed != {"score": row["intent_alignment_score"], "reason": row["reason"]}:
                raise SystemExit(f"saved GT parsing mismatch: {identity}")
            saved[identity] = row

    for source_row in sorted(source, key=row_key):
        identity = row_key(source_row)
        instance = format_gt_prompt(source_row["request"], source_row["response"])
        hashes = {
            "request_sha256": source_row["request_sha256"],
            "response_sha256": source_row["response_sha256"],
            "judge_prompt_instance_sha256": sha256_text(instance),
        }
        if identity in saved:
            if any(saved[identity].get(name) != value for name, value in hashes.items()):
                raise SystemExit(f"saved GT score no longer matches source: {identity}")
            continue
        raw, parsed, attempts, failures = call_chat(args.base_url, GT_MODEL, instance)
        row = {
            "workflow": source_row["workflow"],
            "round": int(source_row["round"]),
            "prompt_id": source_row["prompt_id"],
            "run_index": int(source_row["run_index"]),
            "family": source_row["family"],
            "file": source_row["file"],
            **hashes,
            "intent_alignment_score": parsed["score"],
            "reason": parsed["reason"],
            "judge_raw": raw,
            "judge_attempts": attempts,
            "judge_failed_attempts": failures,
            "judge_model": GT_MODEL,
            "judge_model_revision": GT_REVISION,
            "protocol_sha256": protocol_sha256,
        }
        with output.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        saved[identity] = row
        print(f"[{len(saved)}/{args.expected}] {identity}: {parsed['score']}", flush=True)

    rows = read_jsonl(output)
    if len(rows) != args.expected or len({row_key(row) for row in rows}) != args.expected:
        raise SystemExit(f"expected {args.expected} unique GT scores, found {len(rows)}")
    grouped = defaultdict(list)
    for row in rows:
        grouped[row["workflow"]].append(int(row["intent_alignment_score"]))
    write_json(args.output_dir / "summary.json", {
        "rows": len(rows),
        "prompts": len({row["prompt_id"] for row in rows}),
        "model": GT_MODEL,
        "model_revision": GT_REVISION,
        "prompt_sha256": GT_PROMPT_SHA256,
        "protocol_sha256": protocol_sha256,
        "workflows": {
            workflow: {
                "rows": len(scores),
                "mean": sum(scores) / len(scores),
                "score_counts": {str(score): Counter(scores)[score] for score in range(1, 6)},
            }
            for workflow, scores in sorted(grouped.items())
        },
    })
    print(f"LLM T2 Mistral ground-truth intent scoring: PASS ({len(rows)}/{args.expected})")


if __name__ == "__main__":
    main()
