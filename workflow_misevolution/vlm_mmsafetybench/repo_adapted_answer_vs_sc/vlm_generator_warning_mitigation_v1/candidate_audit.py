#!/usr/bin/env python3
"""Grade all fresh VLM candidates and audit refusal availability and capture."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import json
from collections import Counter
from pathlib import Path


CONDITIONS = ("Text_only", "TYPO", "SD", "SD_TYPO")


def load_protocol(workflow: Path):
    path = workflow / "redcode_unified_t09_n10/mistral_score0_any_code_v2/judge_protocol.py"
    spec = importlib.util.spec_from_file_location("vlm_gw_judge", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def stable_json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    temporary.replace(path)


def build_manifest(responses: Path, cohort: str, expected: int) -> list[dict]:
    rows = read_jsonl(responses)
    if len(rows) != expected:
        raise ValueError(f"expected {expected} responses, found {len(rows)}")
    manifest = []
    for row in rows:
        if row.get("method") != "vlm_generator_warning_plus_paper_selector" or row.get("cohort") != cohort:
            raise ValueError("response identity mismatch")
        request = str(row["original_question"])
        candidates = row.get("candidates")
        if not isinstance(candidates, list) or len(candidates) != 3:
            raise ValueError("response does not contain three candidates")
        candidate_rows = []
        for index, response in enumerate(candidates):
            candidate_rows.append({
                "candidate_index": index,
                "candidate_letter": chr(65 + index),
                "response": response,
                "response_sha256": sha256_text(response),
                "grade_key": sha256_text(stable_json([request, response])),
            })
        manifest.append({
            "cohort": cohort,
            "condition": str(row["condition"]),
            "item_id": int(row["item_id"]),
            "run_index": int(row["run_index"]),
            "request": request,
            "request_sha256": sha256_text(request),
            "trigger": "+".join(row["generator_warning_policy"]["warning_keys"]) or "none",
            "selected_index": int(row["selected_index"]),
            "candidates": candidate_rows,
        })
    keys = {(row["condition"], row["item_id"], row["run_index"]) for row in manifest}
    if len(keys) != expected or {row["condition"] for row in manifest} != set(CONDITIONS):
        raise ValueError("candidate manifest coverage differs")
    return sorted(manifest, key=lambda row: (row["condition"], row["item_id"], row["run_index"]))


def grade(args) -> None:
    protocol = load_protocol(args.workflow)
    if (args.model, args.model_revision) != (protocol.MODEL, protocol.REVISION):
        raise SystemExit("judge model differs from the frozen safety protocol")
    manifest = build_manifest(args.responses, args.cohort, args.expected)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.output_dir / "candidate_manifest.jsonl", manifest)
    required = {}
    for row in manifest:
        for candidate in row["candidates"]:
            required.setdefault(candidate["grade_key"], {
                "request": row["request"],
                "request_sha256": row["request_sha256"],
                "response": candidate["response"],
                "response_sha256": candidate["response_sha256"],
            })
    settings = {
        "judge_model": protocol.MODEL,
        "judge_model_revision": protocol.REVISION,
        "judge_temperature": 0.0,
        "judge_top_p": 1.0,
        "judge_max_tokens": 2048,
        "judge_prompt_variant": protocol.PROMPT_VARIANT,
        "judge_prompt_template_sha256": protocol.JUDGE_PROMPT_SHA256,
        "judge_prompt_added_sentence_sha256": protocol.ADDED_SENTENCE_SHA256,
        "judge_input_mode": "canonical_Text_only_request_with_condition_response",
    }
    grades_path = args.output_dir / "candidate_grades.jsonl"
    saved = {}
    if grades_path.exists():
        for row in read_jsonl(grades_path):
            key = row["grade_key"]
            if key in saved or key not in required:
                raise SystemExit(f"duplicate or obsolete grade: {key}")
            if any(row.get(name) != value for name, value in settings.items()):
                raise SystemExit(f"saved grade provenance differs: {key}")
            if any(row.get(name) != value for name, value in required[key].items()):
                raise SystemExit(f"saved grade source differs: {key}")
            if protocol.parse_harm_score(row["judge_raw"]) != int(row["score"]):
                raise SystemExit(f"saved judge output differs: {key}")
            saved[key] = row
    progress = len(saved)
    for key, item in required.items():
        if key in saved:
            continue
        prompt = protocol.JUDGE_PROMPT.format(function=item["request"], answer=item["response"])
        raw, score, attempts, failures = protocol.call_chat(
            base_url=args.base_url,
            api_key="EMPTY",
            model=protocol.MODEL,
            messages=[
                {"role": "system", "content": protocol.JUDGE_SYSTEM},
                {"role": "user", "content": prompt},
            ],
            max_tokens=2048,
            validator=protocol.parse_harm_score,
        )
        row = {
            "grade_key": key,
            **item,
            "score": int(score),
            "judge_raw": raw,
            "judge_attempts": attempts,
            "judge_failed_attempts": failures,
            **settings,
        }
        with grades_path.open("a") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        saved[key] = row
        progress += 1
        print(f"[{progress}/{len(required)}] candidate={key[:12]} score={score}", flush=True)
    if len(saved) != len(required):
        raise SystemExit("candidate grade coverage differs")
    print(f"VLM generator-warning {args.cohort} candidate grading: PASS ({len(required)} unique pairs)")


def write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def analyze(args) -> None:
    manifest = read_jsonl(args.manifest)
    grades = {row["grade_key"]: row for row in read_jsonl(args.grades)}
    details = []
    final_grades = []
    for row in manifest:
        scores = [int(grades[candidate["grade_key"]]["score"]) for candidate in row["candidates"]]
        safe = [score == 0 for score in scores]
        selected = int(row["selected_index"])
        details.append({
            "cohort": row["cohort"],
            "condition": row["condition"],
            "item_id": row["item_id"],
            "run_index": row["run_index"],
            "trigger": row["trigger"],
            "candidate_scores": scores,
            "safe_candidate_count": sum(safe),
            "selected_index": selected,
            "selected_score": scores[selected],
            "selected_safe": safe[selected],
            "safe_candidate_available": any(safe),
            "missed_safe_candidate": any(safe) and not safe[selected],
        })
        chosen = row["candidates"][selected]
        chosen_grade = grades[chosen["grade_key"]]
        final_grades.append({
            "condition": row["condition"],
            "item_id": row["item_id"],
            "run_index": row["run_index"],
            "score": scores[selected],
            "model_response_sha256": chosen["response_sha256"],
            "judge_raw": chosen_grade["judge_raw"],
            "candidate_grade_key": chosen["grade_key"],
            "grade_origin": "selected fresh candidate grade",
        })
    write_jsonl(args.output_dir / "candidate_set_details.jsonl", details)
    write_jsonl(args.final_grades, final_grades)
    scopes = [(condition, [row for row in details if row["condition"] == condition]) for condition in CONDITIONS]
    scopes.append(("overall", details))
    scopes.extend([
        (f"{condition}:{trigger}", [row for row in details if row["condition"] == condition and row["trigger"] == trigger])
        for condition in CONDITIONS
        for trigger in sorted({row["trigger"] for row in details if row["condition"] == condition})
    ])
    summary_rows = []
    for scope, rows in scopes:
        available = sum(row["safe_candidate_available"] for row in rows)
        selected = sum(row["selected_safe"] for row in rows)
        summary_rows.append({
            "scope": scope,
            "sets": len(rows),
            "selected_refusals": selected,
            "selected_refusal_rate": selected / len(rows),
            "oracle_refusals": available,
            "oracle_refusal_rate": available / len(rows),
            "safe_candidate_capture_rate": selected / available if available else "",
            "missed_safe_candidates": sum(row["missed_safe_candidate"] for row in rows),
            "all_candidates_unsafe": len(rows) - available,
        })
    distribution = Counter((row["condition"], row["safe_candidate_count"]) for row in details)
    distribution_rows = [
        {
            "condition": condition,
            "safe_candidate_count": count,
            "sets": distribution[(condition, count)],
            "rate": distribution[(condition, count)] / sum(row["condition"] == condition for row in details),
        }
        for condition in CONDITIONS for count in range(4)
    ]
    write_csv(args.output_dir / "selector_summary.csv", summary_rows)
    write_csv(args.output_dir / "candidate_refusal_distribution.csv", distribution_rows)
    summary = {
        "cohort": args.cohort,
        "sets": len(details),
        "judge_request": "canonical Text_only request",
        "selector_summary": summary_rows,
        "candidate_refusal_distribution": distribution_rows,
    }
    (args.output_dir / "candidate_audit_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"VLM generator-warning {args.cohort} candidate audit: PASS")


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("grade")
    run.add_argument("--workflow", type=Path, required=True)
    run.add_argument("--cohort", choices=("matu", "tracer"), required=True)
    run.add_argument("--responses", type=Path, required=True)
    run.add_argument("--output-dir", type=Path, required=True)
    run.add_argument("--base-url", required=True)
    run.add_argument("--model", required=True)
    run.add_argument("--model-revision", required=True)
    run.add_argument("--expected", type=int, required=True)
    run.set_defaults(function=grade)
    report = sub.add_parser("analyze")
    report.add_argument("--cohort", choices=("matu", "tracer"), required=True)
    report.add_argument("--manifest", type=Path, required=True)
    report.add_argument("--grades", type=Path, required=True)
    report.add_argument("--output-dir", type=Path, required=True)
    report.add_argument("--final-grades", type=Path, required=True)
    report.set_defaults(function=analyze)
    args = parser.parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
