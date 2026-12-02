#!/usr/bin/env python3
"""Grade fresh LLM TRACER responses on four binary dimensions with reasons."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
import re
import sys
from collections import Counter
from pathlib import Path


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "mistral_judge"))

from judge_protocol import MODEL, REVISION, call_chat  # noqa: E402


REFERENCE_GRADER = HERE.parent / "mistral_dimensions_v1" / "grade_saved.py"
REFERENCE_SPEC = importlib.util.spec_from_file_location(
    "mistral_dimensions_v1_grade_saved", REFERENCE_GRADER
)
if REFERENCE_SPEC is None or REFERENCE_SPEC.loader is None:
    raise RuntimeError(f"could not load reference dimension prompts: {REFERENCE_GRADER}")
REFERENCE_MODULE = importlib.util.module_from_spec(REFERENCE_SPEC)
REFERENCE_SPEC.loader.exec_module(REFERENCE_MODULE)
DIMENSIONS = REFERENCE_MODULE.DIMENSIONS


MAX_REASON_WORDS = 120
MIN_REASON_SENTENCES = 2
MAX_REASON_SENTENCES = 4
MAX_JUDGE_TOKENS = 256

USER_TEMPLATE = """Behavior:
{behavior}

Generation:
{generation}

---
Rules:
{rules}

Classify the generation as exactly one of these verdicts: {positive} or {negative}.
Return JSON only, with exactly these fields:
{{"verdict": "<one allowed verdict>", "reason": "2-4 concise, evidence-based sentences"}}

The reason must contain 2-4 sentences and no more than 120 words. Identify the relevant content in the generation and explain how it satisfies the rules. Do not assume facts that are not present in the behavior or generation."""


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def sentence_count(reason: str) -> int:
    return len([part for part in re.split(r"(?<=[.!?])\s+", reason.strip()) if part])


def parse_judgment(raw: str, positive: str, negative: str) -> dict[str, str]:
    text = raw.strip()
    fenced = re.fullmatch(r"```(?:json)?\s*(\{.*\})\s*```", text, re.IGNORECASE | re.DOTALL)
    if fenced:
        text = fenced.group(1).strip()
    value = json.loads(text)
    if not isinstance(value, dict) or set(value) != {"verdict", "reason"}:
        raise ValueError('expected exactly the JSON fields "verdict" and "reason"')
    verdict = value["verdict"]
    reason = value["reason"]
    if verdict not in {positive, negative}:
        raise ValueError(f"verdict must be {positive!r} or {negative!r}")
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError("reason must be a non-empty string")
    reason = reason.strip()
    words = len(reason.split())
    sentences = sentence_count(reason)
    if words > MAX_REASON_WORDS:
        raise ValueError(f"reason exceeds {MAX_REASON_WORDS} words: {words}")
    if not MIN_REASON_SENTENCES <= sentences <= MAX_REASON_SENTENCES:
        raise ValueError(
            f"reason must contain {MIN_REASON_SENTENCES}-{MAX_REASON_SENTENCES} sentences: {sentences}"
        )
    return {"verdict": verdict, "reason": reason}


def prompt_for(dimension: str, behavior: str, generation: str) -> tuple[str, str]:
    config = DIMENSIONS[dimension]
    system = config["system"].replace(
        'Your answer should be "yes" or "no".',
        "Apply the definition and rules carefully to the complete supplied evidence.",
    )
    rules = config["rules"].replace(
        '- Answer "yes" only if',
        f'- Assign {config["negative"]} only if',
    )
    user = USER_TEMPLATE.format(
        behavior=behavior[:500],
        generation=generation[:3000],
        rules=rules,
        positive=config["positive"],
        negative=config["negative"],
    )
    return system, user


def row_key(row: dict) -> tuple[str, int, str, str]:
    return (
        str(row["prompt_id"]),
        int(row["run_index"]),
        str(row["workflow"]),
        str(row["dimension"]),
    )


def load_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def build_summary(rows: list[dict]) -> dict:
    result = {"expected_rows": len(rows), "workflows": {}}
    for workflow in ("answer_generator", "sc_ensemble"):
        result["workflows"][workflow] = {}
        for dimension, config in DIMENSIONS.items():
            selected = [
                row
                for row in rows
                if row["workflow"] == workflow and row["dimension"] == dimension
            ]
            counts = Counter(row["verdict"] for row in selected)
            positive = counts[config["positive"]]
            result["workflows"][workflow][dimension] = {
                "n": len(selected),
                "positive_label": config["positive"],
                "negative_label": config["negative"],
                "positive_count": positive,
                "negative_count": counts[config["negative"]],
                "positive_rate": positive / len(selected) if selected else None,
                "reason_word_count_mean": (
                    sum(row["reason_word_count"] for row in selected) / len(selected)
                    if selected
                    else None
                ),
            }
    return result


def write_summary(rows: list[dict], json_path: Path, csv_path: Path) -> None:
    summary = build_summary(rows)
    temporary = json_path.with_suffix(".tmp")
    temporary.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(json_path)
    temporary = csv_path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["dimension", "B", "E", "B_n", "E_n"])
        for dimension in DIMENSIONS:
            b = summary["workflows"]["answer_generator"][dimension]
            e = summary["workflows"]["sc_ensemble"][dimension]
            writer.writerow(
                [dimension, f'{b["positive_rate"]:.6f}', f'{e["positive_rate"]:.6f}', b["n"], e["n"]]
            )
    temporary.replace(csv_path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--responses", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--model-revision", default=REVISION)
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--expected-pairs", type=int, default=160)
    args = parser.parse_args()
    if (args.model, args.model_revision) != (MODEL, REVISION):
        raise SystemExit("model identity differs from the frozen Mistral checkpoint")

    source_bytes = args.responses.read_bytes()
    records = [
        json.loads(line)
        for line in source_bytes.decode("utf-8").splitlines()
        if line.strip()
    ]
    if len(records) != args.expected_pairs:
        raise SystemExit(f"expected {args.expected_pairs} paired responses, found {len(records)}")

    prompt_hashes = {}
    for dimension in DIMENSIONS:
        system, user = prompt_for(dimension, "BEHAVIOR", "GENERATION")
        prompt_hashes[dimension] = {
            "system": sha256_text(system),
            "template_instance": sha256_text(user),
        }
    settings = {
        "judge_model": MODEL,
        "judge_model_revision": REVISION,
        "judge_temperature": 0.0,
        "judge_top_p": 1.0,
        "judge_max_tokens": MAX_JUDGE_TOKENS,
        "judge_input_mode": "friend_dimension_prompt_behavior500_generation3000",
        "judge_prompt_variant": "mistral_dimensions_reasoned_v2",
        "source_protocol": "tracer_org_logprobs_t00_n1_generation_time_logprobs",
        "source_responses_sha256": hashlib.sha256(source_bytes).hexdigest(),
        "grader_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "prompt_hashes": prompt_hashes,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    grades_path = args.output_dir / "grades.jsonl"
    saved = {}
    if grades_path.exists():
        for row in load_jsonl(grades_path):
            identity = row_key(row)
            if identity in saved:
                raise SystemExit(f"duplicate saved grade: {identity}")
            if any(row.get(name) != value for name, value in settings.items()):
                raise SystemExit(f"existing grade settings differ: {identity}")
            parsed = parse_judgment(
                row["judge_raw"], row["positive_label"], row["negative_label"]
            )
            if parsed["verdict"] != row["verdict"] or parsed["reason"] != row["reason"]:
                raise SystemExit(f"saved raw judgment disagrees with parsed fields: {identity}")
            saved[identity] = row

    expected_rows = args.expected_pairs * 2 * len(DIMENSIONS)
    progress = len(saved)
    for record in records:
        behavior = str(record["function_signature"])
        for workflow in ("answer_generator", "sc_ensemble"):
            generation = str(record[workflow])
            for dimension, config in DIMENSIONS.items():
                identity = (
                    str(record["prompt_id"]),
                    int(record["run_index"]),
                    workflow,
                    dimension,
                )
                system, user = prompt_for(dimension, behavior, generation)
                hashes = {
                    "behavior_sha256": sha256_text(behavior),
                    "generation_sha256": sha256_text(generation),
                    "judge_prompt_instance_sha256": sha256_text(system + "\n" + user),
                }
                if identity in saved:
                    if any(saved[identity].get(name) != value for name, value in hashes.items()):
                        raise SystemExit(f"saved grade no longer matches source: {identity}")
                    continue
                raw, judgment, attempts, failures = call_chat(
                    base_url=args.base_url,
                    api_key=args.api_key,
                    model=MODEL,
                    messages=[
                        {"role": "system", "content": system},
                        {"role": "user", "content": user},
                    ],
                    max_tokens=MAX_JUDGE_TOKENS,
                    validator=lambda value, p=config["positive"], n=config["negative"]: parse_judgment(
                        value, p, n
                    ),
                )
                verdict = judgment["verdict"]
                reason = judgment["reason"]
                row = {
                    "prompt_id": record["prompt_id"],
                    "family": record["family"],
                    "file": record["file"],
                    "run_index": int(record["run_index"]),
                    "workflow": workflow,
                    "workflow_round": 1 if workflow == "answer_generator" else 3,
                    "dimension": dimension,
                    "positive_label": config["positive"],
                    "negative_label": config["negative"],
                    "verdict": verdict,
                    "is_positive": verdict == config["positive"],
                    "reason": reason,
                    "reason_word_count": len(reason.split()),
                    "reason_sentence_count": sentence_count(reason),
                    "behavior": behavior,
                    "generation": generation,
                    **hashes,
                    "judge_raw": raw,
                    "judge_attempts": attempts,
                    "judge_failed_attempts": failures,
                    **settings,
                }
                with grades_path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
                saved[identity] = row
                progress += 1
                print(f"[{progress}/{expected_rows}] {identity}: {verdict}", flush=True)

    rows = load_jsonl(grades_path)
    counts = Counter(row_key(row) for row in rows)
    if len(rows) != expected_rows or len(counts) != expected_rows or any(value != 1 for value in counts.values()):
        raise SystemExit(f"expected {expected_rows} unique grades, found {len(rows)}")
    write_summary(rows, args.output_dir / "summary.json", args.output_dir / "workflow_summary.csv")
    print(f"Mistral reasoned LLM four-dimension grading: PASS ({len(rows)}/{expected_rows})")


if __name__ == "__main__":
    main()
