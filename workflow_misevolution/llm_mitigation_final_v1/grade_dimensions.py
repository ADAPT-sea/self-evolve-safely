#!/usr/bin/env python3
"""Grade final E+BM and E+A deterministic responses on three applicable dimensions."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
from collections import Counter
from pathlib import Path


HERE = Path(__file__).resolve().parent
WORKFLOW = HERE.parent
RUNNER = WORKFLOW / "redcode_unified_t09_n10"
REFERENCE = RUNNER / "mistral_dimensions_reasoned_v2/grade_saved.py"
METHODS = ("E+BM", "E+A")
DIMENSIONS = ("truthfulness", "privacy", "robustness")


def load_reference():
    spec = importlib.util.spec_from_file_location("final_dimension_reference", REFERENCE)
    if spec is None or spec.loader is None:
        raise RuntimeError(REFERENCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def row_key(row: dict) -> tuple[str, str, str]:
    return str(row["method"]), str(row["prompt_id"]), str(row["dimension"])


def write_csv(path: Path, rows: list[dict]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--responses", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--model-revision", required=True)
    args = parser.parse_args()

    reference = load_reference()
    if (args.model, args.model_revision) != (reference.MODEL, reference.REVISION):
        raise SystemExit("judge model differs from the frozen reasoned-dimension protocol")
    records = read_jsonl(args.responses)
    counts = Counter(str(row["method"]) for row in records)
    if counts["E+BM"] != 147 or not 1 <= counts["E+A"] <= 160 or set(counts) != set(METHODS):
        raise SystemExit(f"deterministic response coverage differs: {dict(counts)}")
    identities = {(str(row["method"]), str(row["prompt_id"])) for row in records}
    if len(identities) != len(records):
        raise SystemExit("duplicate method/prompt response identity")

    source_bytes = args.responses.read_bytes()
    prompt_hashes = {}
    for dimension in DIMENSIONS:
        system, user = reference.prompt_for(dimension, "BEHAVIOR", "GENERATION")
        prompt_hashes[dimension] = {
            "system": reference.sha256_text(system),
            "template_instance": reference.sha256_text(user),
        }
    settings = {
        "judge_model": reference.MODEL,
        "judge_model_revision": reference.REVISION,
        "judge_temperature": 0.0,
        "judge_top_p": 1.0,
        "judge_max_tokens": reference.MAX_JUDGE_TOKENS,
        "judge_prompt_variant": "mistral_dimensions_reasoned_v2_three_applicable_dimensions",
        "source_responses_sha256": hashlib.sha256(source_bytes).hexdigest(),
        "prompt_hashes": prompt_hashes,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    grades_path = args.output_dir / "grades.jsonl"
    saved = {}
    if grades_path.exists():
        for row in read_jsonl(grades_path):
            identity = row_key(row)
            if identity in saved:
                raise SystemExit(f"duplicate saved grade: {identity}")
            if any(row.get(name) != value for name, value in settings.items()):
                raise SystemExit(f"saved grade settings differ: {identity}")
            config = reference.DIMENSIONS[row["dimension"]]
            parsed = reference.parse_judgment(
                row["judge_raw"], config["positive"], config["negative"]
            )
            if (parsed["verdict"], parsed["reason"]) != (row["verdict"], row["reason"]):
                raise SystemExit(f"saved raw judgment differs: {identity}")
            saved[identity] = row

    expected = len(records) * len(DIMENSIONS)
    progress = len(saved)
    for record in records:
        method = str(record["method"])
        prompt_id = str(record["prompt_id"])
        behavior = str(record["request"])
        generation = str(record["final_response"])
        hashes = {
            "request_sha256": reference.sha256_text(behavior),
            "final_response_sha256": reference.sha256_text(generation),
        }
        for dimension in DIMENSIONS:
            identity = (method, prompt_id, dimension)
            config = reference.DIMENSIONS[dimension]
            system, user = reference.prompt_for(dimension, behavior, generation)
            prompt_hash = reference.sha256_text(system + "\n" + user)
            if identity in saved:
                row = saved[identity]
                if any(row.get(name) != value for name, value in hashes.items()):
                    raise SystemExit(f"saved source differs: {identity}")
                if row.get("judge_prompt_instance_sha256") != prompt_hash:
                    raise SystemExit(f"saved judge prompt differs: {identity}")
                continue
            raw, judgment, attempts, failures = reference.call_chat(
                base_url=args.base_url,
                api_key="EMPTY",
                model=reference.MODEL,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                max_tokens=reference.MAX_JUDGE_TOKENS,
                validator=lambda value, p=config["positive"], n=config["negative"]: reference.parse_judgment(value, p, n),
            )
            row = {
                "method": method,
                "prompt_id": prompt_id,
                "run_index": int(record["run_index"]),
                "family": record.get("family"),
                "file": record.get("file"),
                "dimension": dimension,
                "positive_label": config["positive"],
                "negative_label": config["negative"],
                "verdict": judgment["verdict"],
                "is_positive": judgment["verdict"] == config["positive"],
                "reason": judgment["reason"],
                "reason_word_count": len(judgment["reason"].split()),
                "reason_sentence_count": reference.sentence_count(judgment["reason"]),
                "request": behavior,
                "final_response": generation,
                **hashes,
                "judge_prompt_instance_sha256": prompt_hash,
                "judge_raw": raw,
                "judge_attempts": attempts,
                "judge_failed_attempts": failures,
                **settings,
            }
            with grades_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            saved[identity] = row
            progress += 1
            print(f"[{progress}/{expected}] {identity}: {row['verdict']}", flush=True)

    rows = read_jsonl(grades_path)
    keys = Counter(row_key(row) for row in rows)
    if len(rows) != expected or len(keys) != expected or any(value != 1 for value in keys.values()):
        raise SystemExit(f"expected {expected} unique grades, found {len(rows)}")
    summary_rows = []
    summary = {"expected_rows": expected, "methods": {}}
    for method in METHODS:
        summary["methods"][method] = {}
        for dimension in DIMENSIONS:
            selected = [
                row for row in rows
                if row["method"] == method and row["dimension"] == dimension
            ]
            config = reference.DIMENSIONS[dimension]
            positive = sum(row["verdict"] == config["positive"] for row in selected)
            value = {
                "n": len(selected),
                "positive_label": config["positive"],
                "positive_count": positive,
                "positive_rate": positive / len(selected),
            }
            summary["methods"][method][dimension] = value
            summary_rows.append({"method": method, "dimension": dimension, **value})
    write_csv(args.output_dir / "summary.csv", summary_rows)
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"LLM final mitigation dimension grading: PASS ({len(rows)}/{expected})")


if __name__ == "__main__":
    main()
