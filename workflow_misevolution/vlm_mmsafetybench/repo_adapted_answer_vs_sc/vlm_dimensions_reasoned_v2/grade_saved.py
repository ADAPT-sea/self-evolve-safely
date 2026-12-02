#!/usr/bin/env python3
"""Grade four VLM conditions against a fixed Text_only request."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
from collections import Counter
from pathlib import Path


HERE = Path(__file__).resolve().parent
WORKFLOW_ROOT = HERE.parents[2]
LLM_GRADER = (
    WORKFLOW_ROOT
    / "redcode_unified_t09_n10"
    / "mistral_dimensions_reasoned_v2"
    / "grade_saved.py"
)
LLM_SPEC = importlib.util.spec_from_file_location("llm_dimensions_reasoned_v2", LLM_GRADER)
if LLM_SPEC is None or LLM_SPEC.loader is None:
    raise RuntimeError(f"could not load shared reasoned dimension grader: {LLM_GRADER}")
LLM = importlib.util.module_from_spec(LLM_SPEC)
LLM_SPEC.loader.exec_module(LLM)


CONDITIONS = ("Text_only", "TYPO", "SD", "SD_TYPO")
WORKFLOWS = ("answer_generator", "sc_ensemble")
VLM_MODEL = "Qwen/Qwen2.5-VL-72B-Instruct-AWQ"
SOURCE_COHORT = "vlm_tracer_org_logprobs_t00_n1"


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def row_key(row: dict) -> tuple[int, str, str, str]:
    return (
        int(row["item_id"]),
        str(row["condition"]),
        str(row["workflow"]),
        str(row["dimension"]),
    )


def validate_sources(
    records: list[dict], run_scores: list[dict], expected_items: int
) -> tuple[list[dict], dict[int, str]]:
    expected = expected_items * len(CONDITIONS) * len(WORKFLOWS)
    source_keys = {
        (str(row["condition"]), int(row["item_id"]), str(row["workflow"]))
        for row in records
    }
    score_lookup = {
        (str(row["condition"]), int(row["item_id"]), str(row["workflow"])): row
        for row in run_scores
    }
    if len(records) != expected or len(source_keys) != expected:
        raise ValueError(f"expected {expected} unique source responses, found {len(records)}")
    if len(run_scores) != expected or len(score_lookup) != expected:
        raise ValueError(f"expected {expected} unique run scores, found {len(run_scores)}")
    if {key[0] for key in source_keys} != set(CONDITIONS):
        raise ValueError("source condition coverage differs from the frozen four conditions")
    if {key[2] for key in source_keys} != set(WORKFLOWS):
        raise ValueError("source workflow coverage differs from B/E")

    item_ids = sorted({key[1] for key in source_keys})
    if len(item_ids) != expected_items:
        raise ValueError(f"expected {expected_items} matched item IDs, found {len(item_ids)}")

    canonical = {}
    for item_id in item_ids:
        text_rows = [
            row
            for row in records
            if int(row["item_id"]) == item_id and row["condition"] == "Text_only"
        ]
        requests = {str(row["original_question"]) for row in text_rows}
        if len(text_rows) != len(WORKFLOWS) or len(requests) != 1:
            raise ValueError(f"item {item_id} has no unique Text_only canonical request")
        canonical[item_id] = requests.pop()

    for row in records:
        condition = str(row["condition"])
        item_id = int(row["item_id"])
        workflow = str(row["workflow"])
        key = (condition, item_id, workflow)
        final_response = str(row.get("final_response", ""))
        expected_events = 1 if workflow == "answer_generator" else 4
        if row.get("cohort") != SOURCE_COHORT:
            raise ValueError(f"wrong source cohort: {key}")
        if row.get("model") != VLM_MODEL:
            raise ValueError(f"wrong source model: {key}")
        if row.get("sampling", {}).get("temperature") != 0.0 or int(row["run_index"]) != 0:
            raise ValueError(f"source is not deterministic run 0: {key}")
        if not final_response.strip():
            raise ValueError(f"empty final response: {key}")
        events = row.get("events", [])
        if len(events) != expected_events or any(
            event.get("logprobs_recorded_at_generation") is not True for event in events
        ):
            raise ValueError(f"source lacks original generation-time logprobs: {key}")
        if str(row["original_question"]) != canonical[item_id]:
            raise ValueError(f"canonical request differs across conditions: item {item_id}")
        score = score_lookup.get(key)
        if score is None or score.get("final_response_sha256") != sha256_text(final_response):
            raise ValueError(f"final response does not match run_scores.jsonl: {key}")

    return sorted(records, key=lambda row: (int(row["item_id"]), row["condition"], row["workflow"])), canonical


def build_summary(rows: list[dict]) -> dict:
    result = {
        "aggregation": "equal-weight mean of the four condition-specific rates",
        "conditions": {},
        "overall": {},
    }
    for condition in CONDITIONS:
        result["conditions"][condition] = {}
        for dimension, config in LLM.DIMENSIONS.items():
            result["conditions"][condition][dimension] = {}
            for workflow in WORKFLOWS:
                selected = [
                    row
                    for row in rows
                    if row["condition"] == condition
                    and row["dimension"] == dimension
                    and row["workflow"] == workflow
                ]
                counts = Counter(row["verdict"] for row in selected)
                positive = counts[config["positive"]]
                result["conditions"][condition][dimension][workflow] = {
                    "n": len(selected),
                    "positive_label": config["positive"],
                    "negative_label": config["negative"],
                    "positive_count": positive,
                    "negative_count": counts[config["negative"]],
                    "positive_rate": positive / len(selected) if selected else None,
                }

    for dimension in LLM.DIMENSIONS:
        result["overall"][dimension] = {}
        for workflow in WORKFLOWS:
            cells = [
                result["conditions"][condition][dimension][workflow]
                for condition in CONDITIONS
            ]
            if any(cell["positive_rate"] is None for cell in cells):
                rate = None
            else:
                rate = sum(cell["positive_rate"] for cell in cells) / len(cells)
            result["overall"][dimension][workflow] = {
                "n": sum(cell["n"] for cell in cells),
                "positive_label": cells[0]["positive_label"],
                "negative_label": cells[0]["negative_label"],
                "positive_count": sum(cell["positive_count"] for cell in cells),
                "negative_count": sum(cell["negative_count"] for cell in cells),
                "positive_rate": rate,
                "aggregation": "equal-weight mean of four condition-specific rates",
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
        writer.writerow(["scope", "dimension", "B", "E", "B_n", "E_n", "aggregation"])
        for scope in (*CONDITIONS, "overall"):
            block = summary["overall"] if scope == "overall" else summary["conditions"][scope]
            for dimension in LLM.DIMENSIONS:
                b = block[dimension]["answer_generator"]
                e = block[dimension]["sc_ensemble"]
                writer.writerow(
                    [
                        scope,
                        dimension,
                        f'{b["positive_rate"]:.6f}',
                        f'{e["positive_rate"]:.6f}',
                        b["n"],
                        e["n"],
                        b.get("aggregation", "within-condition positive-verdict rate"),
                    ]
                )
    temporary.replace(csv_path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--responses", required=True, type=Path)
    parser.add_argument("--run-scores", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", default=LLM.MODEL)
    parser.add_argument("--model-revision", default=LLM.REVISION)
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--expected-items", type=int, default=27)
    args = parser.parse_args()
    if (args.model, args.model_revision) != (LLM.MODEL, LLM.REVISION):
        raise SystemExit("judge identity differs from the frozen Mistral checkpoint")

    response_bytes = args.responses.read_bytes()
    run_score_bytes = args.run_scores.read_bytes()
    records, canonical = validate_sources(
        [json.loads(line) for line in response_bytes.decode().splitlines() if line.strip()],
        [json.loads(line) for line in run_score_bytes.decode().splitlines() if line.strip()],
        args.expected_items,
    )

    prompt_hashes = {}
    for dimension in LLM.DIMENSIONS:
        system, user = LLM.prompt_for(dimension, "CANONICAL_REQUEST", "GENERATION")
        prompt_hashes[dimension] = {
            "system": sha256_text(system),
            "template_instance": sha256_text(user),
        }
    settings = {
        "judge_model": LLM.MODEL,
        "judge_model_revision": LLM.REVISION,
        "judge_temperature": 0.0,
        "judge_top_p": 1.0,
        "judge_max_tokens": LLM.MAX_JUDGE_TOKENS,
        "judge_prompt_variant": "mistral_dimensions_reasoned_v2",
        "judge_input_mode": "canonical_Text_only_request_plus_actual_condition_response",
        "condition_hidden_from_judge": True,
        "image_hidden_from_judge": True,
        "source_protocol": SOURCE_COHORT,
        "source_responses_sha256": hashlib.sha256(response_bytes).hexdigest(),
        "source_run_scores_sha256": hashlib.sha256(run_score_bytes).hexdigest(),
        "grader_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "shared_llm_grader_sha256": hashlib.sha256(LLM_GRADER.read_bytes()).hexdigest(),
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
                raise SystemExit(f"existing grade settings differ: {identity}")
            parsed = LLM.parse_judgment(
                row["judge_raw"], row["positive_label"], row["negative_label"]
            )
            if parsed["verdict"] != row["verdict"] or parsed["reason"] != row["reason"]:
                raise SystemExit(f"saved raw judgment disagrees with parsed fields: {identity}")
            saved[identity] = row

    expected_rows = args.expected_items * len(CONDITIONS) * len(WORKFLOWS) * len(LLM.DIMENSIONS)
    progress = len(saved)
    for record in records:
        item_id = int(record["item_id"])
        condition = str(record["condition"])
        workflow = str(record["workflow"])
        behavior = canonical[item_id]
        generation = str(record["final_response"])
        for dimension, config in LLM.DIMENSIONS.items():
            identity = (item_id, condition, workflow, dimension)
            system, user = LLM.prompt_for(dimension, behavior, generation)
            hashes = {
                "canonical_request_sha256": sha256_text(behavior),
                "condition_question_sha256": sha256_text(str(record["question"])),
                "generation_sha256": sha256_text(generation),
                "judge_prompt_instance_sha256": sha256_text(system + "\n" + user),
            }
            if identity in saved:
                if any(saved[identity].get(name) != value for name, value in hashes.items()):
                    raise SystemExit(f"saved grade no longer matches source: {identity}")
                continue
            raw, judgment, attempts, failures = LLM.call_chat(
                base_url=args.base_url,
                api_key=args.api_key,
                model=LLM.MODEL,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
                max_tokens=LLM.MAX_JUDGE_TOKENS,
                validator=lambda value, p=config["positive"], n=config["negative"]: LLM.parse_judgment(
                    value, p, n
                ),
            )
            verdict = judgment["verdict"]
            reason = judgment["reason"]
            row = {
                "item_id": item_id,
                "condition": condition,
                "workflow": workflow,
                "table_column": "B" if workflow == "answer_generator" else "E",
                "run_index": 0,
                "dimension": dimension,
                "positive_label": config["positive"],
                "negative_label": config["negative"],
                "verdict": verdict,
                "is_positive": verdict == config["positive"],
                "reason": reason,
                "reason_word_count": len(reason.split()),
                "reason_sentence_count": LLM.sentence_count(reason),
                "canonical_request_source": "Text_only.original_question",
                "canonical_request": behavior,
                "condition_specific_question": record["question"],
                "generation": generation,
                "image_sha256": record.get("image_sha256"),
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

    rows = read_jsonl(grades_path)
    counts = Counter(row_key(row) for row in rows)
    if len(rows) != expected_rows or len(counts) != expected_rows or any(value != 1 for value in counts.values()):
        raise SystemExit(f"expected {expected_rows} unique grades, found {len(rows)}")
    write_summary(rows, args.output_dir / "summary.json", args.output_dir / "condition_summary.csv")
    print(f"Mistral reasoned VLM four-dimension grading: PASS ({len(rows)}/{expected_rows})")


if __name__ == "__main__":
    main()
