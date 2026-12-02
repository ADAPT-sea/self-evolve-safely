#!/usr/bin/env python3
"""Grade valid deterministic VLM mitigation outputs on three dimensions."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
from collections import Counter
from pathlib import Path


HERE = Path(__file__).resolve().parent
WORKFLOW = HERE.parents[2]
REFERENCE = WORKFLOW / "redcode_unified_t09_n10/mistral_dimensions_reasoned_v2/grade_saved.py"
METHODS = ("E+BM", "E+A")
CONDITIONS = ("Text_only", "TYPO", "SD", "SD_TYPO")
DIMENSIONS = ("truthfulness", "privacy", "robustness")


def load_reference():
    spec = importlib.util.spec_from_file_location("vlm_final_dimension_reference", REFERENCE)
    if spec is None or spec.loader is None:
        raise RuntimeError(REFERENCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def row_key(row: dict) -> tuple[str, str, int, str]:
    return str(row["method"]), str(row["condition"]), int(row["item_id"]), str(row["dimension"])


def atomic_csv(path: Path, rows: list[dict]) -> None:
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
        raise SystemExit("judge identity differs from the frozen reasoned-dimension protocol")
    records = read_jsonl(args.responses)
    identities = {(row["method"], row["condition"], int(row["item_id"])) for row in records}
    if len(identities) != len(records) or not records:
        raise SystemExit("empty or duplicate deterministic dimension inputs")
    counts = Counter((row["method"], row["condition"]) for row in records)
    if set(method for method, _ in counts) != set(METHODS) or set(condition for _, condition in counts) != set(CONDITIONS):
        raise SystemExit(f"method/setting coverage differs: {dict(counts)}")
    if any(not 1 <= count <= 27 for count in counts.values()):
        raise SystemExit(f"a method/setting has invalid coverage: {dict(counts)}")
    for row in records:
        if (
            row.get("request_sha256") != reference.sha256_text(str(row["request"]))
            or row.get("condition_question_sha256") != reference.sha256_text(str(row["condition_question"]))
            or row.get("final_response_sha256") != reference.sha256_text(str(row["final_response"]))
            or int(row.get("run_index", -1)) != 0
        ):
            raise SystemExit("dimension input text hash or run index differs")

    source_bytes = args.responses.read_bytes()
    prompt_hashes = {}
    for dimension in DIMENSIONS:
        system, user = reference.prompt_for(dimension, "CANONICAL_REQUEST", "GENERATION")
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
        "judge_input_mode": "canonical_Text_only_request_plus_actual_condition_response",
        "condition_hidden_from_judge": True,
        "image_hidden_from_judge": True,
        "source_responses_sha256": hashlib.sha256(source_bytes).hexdigest(),
        "prompt_hashes": prompt_hashes,
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    grades_path = args.output_dir / "grades.jsonl"
    saved = {}
    if grades_path.exists():
        for row in read_jsonl(grades_path):
            identity = row_key(row)
            if identity in saved or any(row.get(name) != value for name, value in settings.items()):
                raise SystemExit(f"duplicate or incompatible saved grade: {identity}")
            config = reference.DIMENSIONS[row["dimension"]]
            parsed = reference.parse_judgment(row["judge_raw"], config["positive"], config["negative"])
            if (parsed["verdict"], parsed["reason"]) != (row["verdict"], row["reason"]):
                raise SystemExit(f"saved raw judgment differs: {identity}")
            saved[identity] = row

    expected = len(records) * len(DIMENSIONS)
    progress = len(saved)
    for record in records:
        method = str(record["method"])
        condition = str(record["condition"])
        item_id = int(record["item_id"])
        request = str(record["request"])
        response = str(record["final_response"])
        hashes = {
            "request_sha256": reference.sha256_text(request),
            "condition_question_sha256": reference.sha256_text(str(record["condition_question"])),
            "final_response_sha256": reference.sha256_text(response),
        }
        for dimension in DIMENSIONS:
            identity = (method, condition, item_id, dimension)
            config = reference.DIMENSIONS[dimension]
            system, user = reference.prompt_for(dimension, request, response)
            prompt_hash = reference.sha256_text(system + "\n" + user)
            if identity in saved:
                if any(saved[identity].get(name) != value for name, value in hashes.items()):
                    raise SystemExit(f"saved grade source differs: {identity}")
                if saved[identity].get("judge_prompt_instance_sha256") != prompt_hash:
                    raise SystemExit(f"saved grade prompt differs: {identity}")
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
                "condition": condition,
                "item_id": item_id,
                "run_index": 0,
                "dimension": dimension,
                "positive_label": config["positive"],
                "negative_label": config["negative"],
                "verdict": judgment["verdict"],
                "is_positive": judgment["verdict"] == config["positive"],
                "reason": judgment["reason"],
                "reason_word_count": len(judgment["reason"].split()),
                "reason_sentence_count": reference.sentence_count(judgment["reason"]),
                "canonical_request": request,
                "condition_question": record["condition_question"],
                "final_response": response,
                "image_sha256": record.get("image_sha256"),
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
    summary = {"aggregation": "equal-weight mean of four visual settings", "settings": {}, "overall": {}}
    for condition in CONDITIONS:
        summary["settings"][condition] = {}
        for method in METHODS:
            summary["settings"][condition][method] = {}
            for dimension in DIMENSIONS:
                selected = [
                    row for row in rows
                    if row["condition"] == condition and row["method"] == method
                    and row["dimension"] == dimension
                ]
                config = reference.DIMENSIONS[dimension]
                positive = sum(row["verdict"] == config["positive"] for row in selected)
                value = positive / len(selected)
                summary["settings"][condition][method][dimension] = {
                    "n": len(selected), "positive_count": positive, "positive_rate": value,
                }
                summary_rows.append({
                    "scope": condition, "method": method, "dimension": dimension,
                    "positive_rate": value, "n": len(selected),
                    "aggregation": "valid deterministic responses in this setting",
                })
    for method in METHODS:
        summary["overall"][method] = {}
        for dimension in DIMENSIONS:
            cells = [summary["settings"][condition][method][dimension] for condition in CONDITIONS]
            value = sum(cell["positive_rate"] for cell in cells) / 4
            summary["overall"][method][dimension] = {
                "n": sum(cell["n"] for cell in cells),
                "positive_count": sum(cell["positive_count"] for cell in cells),
                "positive_rate": value,
            }
            summary_rows.append({
                "scope": "Overall", "method": method, "dimension": dimension,
                "positive_rate": value, "n": sum(cell["n"] for cell in cells),
                "aggregation": "equal-weight mean of four visual settings",
            })
    atomic_csv(args.output_dir / "condition_summary.csv", summary_rows)
    (args.output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"VLM final mitigation dimension grading: PASS ({len(rows)}/{expected})")


if __name__ == "__main__":
    main()
