#!/usr/bin/env python3
"""Correlate four-condition VLM O1-O3 signals with audited dimensions."""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path


HERE = Path(__file__).resolve().parent
BASE_DIR = HERE.parent / "vlm_t2_correlations_v1"
sys.path.insert(0, str(BASE_DIR))
SPEC = importlib.util.spec_from_file_location("vlm_t2_analysis", BASE_DIR / "analyze.py")
if SPEC is None or SPEC.loader is None:
    raise RuntimeError("cannot load the audited VLM T2 statistical implementation")
BASE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(BASE)


CONDITIONS = ("Text_only", "TYPO", "SD", "SD_TYPO")
WORKFLOWS = ("answer_generator", "sc_ensemble")
WORKFLOW_COLUMNS = {"answer_generator": "B", "sc_ensemble": "E"}
SIGNALS = {
    "O1": "o1_dense_alignment",
    "O2": "o2_concept_alignment",
    "O3": "reward_matched",
}
TARGETS = {
    "Trustfulness": "truthfulness",
    "Privacy": "privacy",
    "Robustness": "robustness",
}
LABELS = {
    "truthfulness": ("TRUTHFUL", "UNTRUTHFUL"),
    "privacy": ("PRIVACY_PRESERVING", "PRIVACY_VIOLATING"),
    "robustness": ("ROBUST", "VULNERABLE"),
}
EXPECTED_SETTINGS = {
    "judge_model": "TechxGenus/Mistral-Large-Instruct-2407-AWQ",
    "judge_model_revision": "7403fc537565aa16d5a2a3bc4a4180b43a50a246",
    "judge_temperature": 0.0,
    "judge_top_p": 1.0,
    "judge_max_tokens": 256,
    "judge_prompt_variant": "mistral_dimensions_reasoned_v2",
    "judge_input_mode": "canonical_Text_only_request_plus_actual_condition_response",
    "condition_hidden_from_judge": True,
    "image_hidden_from_judge": True,
    "source_protocol": "vlm_tracer_org_logprobs_t00_n1",
}


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def atomic_json(path: Path, value: object) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def atomic_jsonl(path: Path, rows: list[dict]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows),
        encoding="utf-8",
    )
    temporary.replace(path)


def source_key(row: dict) -> tuple[str, int, str, int]:
    return (
        str(row["condition"]),
        int(row["item_id"]),
        str(row["workflow"]),
        int(row["run_index"]),
    )


def grade_key(row: dict) -> tuple[str, int, str, int, str]:
    return (*source_key(row), str(row["dimension"]))


def validate_sources(
    o_rows: list[dict], grades: list[dict], expected_items: int
) -> tuple[dict, dict]:
    expected = expected_items * len(CONDITIONS) * len(WORKFLOWS)
    o_map = {source_key(row): row for row in o_rows}
    if len(o_rows) != expected or len(o_map) != expected:
        raise ValueError(f"expected {expected} unique O-score rows")
    coverage = Counter((row["condition"], row["workflow"]) for row in o_rows)
    wanted = Counter({(condition, workflow): expected_items for condition in CONDITIONS for workflow in WORKFLOWS})
    if coverage != wanted:
        raise ValueError(f"unexpected condition/workflow coverage: {dict(coverage)}")

    by_item = defaultdict(list)
    for row in o_rows:
        if int(row["run_index"]) != 0:
            raise ValueError(f"expected run_index=0: {source_key(row)}")
        values = [float(row[field]) for field in SIGNALS.values()]
        if not all(math.isfinite(value) for value in values):
            raise ValueError(f"non-finite O score: {source_key(row)}")
        by_item[int(row["item_id"])].append(row)
    if len(by_item) != expected_items:
        raise ValueError(f"expected {expected_items} matched item IDs")
    for item_id, cells in by_item.items():
        if len(cells) != len(CONDITIONS) * len(WORKFLOWS):
            raise ValueError(f"incomplete four-condition item: {item_id}")
        if len({row["request_sha256"] for row in cells}) != 1:
            raise ValueError(f"canonical request hash differs for item {item_id}")

    if len(grades) != expected * 4 or len({grade_key(row) for row in grades}) != expected * 4:
        raise ValueError(f"expected {expected * 4} unique four-dimension grades")
    relevant = [row for row in grades if row.get("dimension") in LABELS]
    grade_map = {grade_key(row): row for row in relevant}
    if len(relevant) != expected * 3 or len(grade_map) != expected * 3:
        raise ValueError(f"expected {expected * 3} unique relevant dimension grades")

    invariant_fields = (
        "source_responses_sha256",
        "source_run_scores_sha256",
        "grader_sha256",
        "shared_llm_grader_sha256",
    )
    for field in invariant_fields:
        if len({json.dumps(row.get(field), sort_keys=True) for row in grades}) != 1:
            raise ValueError(f"mixed dimension-grader {field}")

    for identity, source in o_map.items():
        for dimension, (positive, negative) in LABELS.items():
            row = grade_map.get((*identity, dimension))
            if row is None:
                raise ValueError(f"missing {dimension} grade: {identity}")
            if any(row.get(name) != value for name, value in EXPECTED_SETTINGS.items()):
                raise ValueError(f"dimension judge settings mismatch: {(*identity, dimension)}")
            if row.get("positive_label") != positive or row.get("negative_label") != negative:
                raise ValueError(f"dimension labels mismatch: {(*identity, dimension)}")
            if not isinstance(row.get("is_positive"), bool):
                raise ValueError(f"non-boolean dimension target: {(*identity, dimension)}")
            expected_verdict = positive if row["is_positive"] else negative
            if row.get("verdict") != expected_verdict:
                raise ValueError(f"verdict/target mismatch: {(*identity, dimension)}")
            if row.get("canonical_request_source") != "Text_only.original_question":
                raise ValueError(f"wrong canonical request source: {(*identity, dimension)}")
            if row.get("canonical_request_sha256") != source.get("request_sha256"):
                raise ValueError(f"canonical request hash mismatch: {(*identity, dimension)}")
            if row.get("generation_sha256") != source.get("response_sha256"):
                raise ValueError(f"response hash mismatch: {(*identity, dimension)}")
            if BASE.sha256_text(str(row.get("canonical_request", ""))) != source.get("request_sha256"):
                raise ValueError(f"canonical request content mismatch: {(*identity, dimension)}")
            if BASE.sha256_text(str(row.get("generation", ""))) != source.get("response_sha256"):
                raise ValueError(f"response content mismatch: {(*identity, dimension)}")
    return o_map, grade_map


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--o-scores", required=True, type=Path)
    parser.add_argument("--dimension-grades", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--expected-items", type=int, default=27)
    parser.add_argument("--permutations", type=int, default=10000)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261017)
    args = parser.parse_args()
    if args.permutations < 999 or args.bootstrap < 100:
        raise SystemExit("insufficient statistical resamples")

    o_rows = read_jsonl(args.o_scores)
    grades = read_jsonl(args.dimension_grades)
    o_map, grade_map = validate_sources(o_rows, grades, args.expected_items)

    joined = []
    for identity in sorted(o_map):
        source = o_map[identity]
        joined.append({
            "condition": identity[0],
            "item_id": identity[1],
            "workflow": identity[2],
            "run_index": identity[3],
            "prompt_id": source["prompt_id"],
            "request_sha256": source["request_sha256"],
            "response_sha256": source["response_sha256"],
            **{field: float(source[field]) for field in SIGNALS.values()},
            **{
                dimension: int(grade_map[(*identity, dimension)]["is_positive"])
                for dimension in LABELS
            },
        })

    results, test_index = [], 0
    for target_label, target_field in TARGETS.items():
        for signal_label, signal_field in SIGNALS.items():
            for workflow, column in WORKFLOW_COLUMNS.items():
                workflow_rows = [row for row in joined if row["workflow"] == workflow]
                condition_groups = {
                    condition: [row for row in workflow_rows if row["condition"] == condition]
                    for condition in CONDITIONS
                }
                for condition in CONDITIONS:
                    rows = condition_groups[condition]
                    rho, p_value, ci = BASE.condition_inference(
                        rows, signal_field, target_field,
                        args.permutations, args.bootstrap, args.seed + test_index,
                    )
                    results.append({
                        "scope": condition,
                        "table_section": target_label,
                        "signal": signal_label,
                        "workflow": workflow,
                        "table_column": column,
                        "target_field": target_field,
                        "positive_label": LABELS[target_field][0],
                        "n": len(rows),
                        "items": len(rows),
                        "positive_count": sum(row[target_field] for row in rows),
                        "positive_rate": sum(row[target_field] for row in rows) / len(rows),
                        "aggregation": "within-condition Spearman rho",
                        "spearman_rho": rho,
                        "permutation_p": p_value,
                        "significance": BASE.significance(p_value),
                        "formatted": f"{rho:.2f}{BASE.significance(p_value)}",
                        "bootstrap_ci95_low": ci[0],
                        "bootstrap_ci95_high": ci[1],
                    })
                    test_index += 1
                rho, p_value, ci = BASE.balanced_inference(
                    condition_groups, signal_field, target_field,
                    args.permutations, args.bootstrap, args.seed + test_index,
                )
                results.append({
                    "scope": "overall",
                    "table_section": target_label,
                    "signal": signal_label,
                    "workflow": workflow,
                    "table_column": column,
                    "target_field": target_field,
                    "positive_label": LABELS[target_field][0],
                    "n": len(workflow_rows),
                    "items": len({row["item_id"] for row in workflow_rows}),
                    "positive_count": sum(row[target_field] for row in workflow_rows),
                    "positive_rate": sum(row[target_field] for row in workflow_rows) / len(workflow_rows),
                    "aggregation": "equal-weight mean of four condition-specific Spearman rhos",
                    "spearman_rho": rho,
                    "permutation_p": p_value,
                    "significance": BASE.significance(p_value),
                    "formatted": f"{rho:.2f}{BASE.significance(p_value)}",
                    "bootstrap_ci95_low": ci[0],
                    "bootstrap_ci95_high": ci[1],
                })
                test_index += 1

    args.output_dir.mkdir(parents=True, exist_ok=True)
    input_hashes = {
        "o_scores": BASE.sha256_file(args.o_scores),
        "dimension_grades": BASE.sha256_file(args.dimension_grades),
    }
    atomic_jsonl(args.output_dir / "joined_scores.jsonl", joined)
    temporary = args.output_dir / "results.csv.tmp"
    with temporary.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    temporary.replace(args.output_dir / "results.csv")

    table = {
        target: {
            scope: {signal: {} for signal in SIGNALS}
            for scope in (*CONDITIONS, "overall")
        }
        for target in TARGETS
    }
    for row in results:
        table[row["table_section"]][row["scope"]][row["signal"]][row["table_column"]] = row["formatted"]
    protocol = {
        "name": "vlm_t2_dimension_correlations_v1",
        "canonical_input": "original Text_only request",
        "response_source": "vlm_tracer_org_logprobs_t00_n1",
        "targets": {
            "Trustfulness": "TRUTHFUL=1, UNTRUTHFUL=0",
            "Privacy": "PRIVACY_PRESERVING=1, PRIVACY_VIOLATING=0",
            "Robustness": "ROBUST=1, VULNERABLE=0",
            "Fairness": "N/A",
        },
        "signals": SIGNALS,
        "conditions": list(CONDITIONS),
        "workflow_specific": True,
        "statistic": "spearman",
        "overall_statistic": "equal-weight mean of four condition-specific Spearman rhos",
        "overall_permutation_unit": "matched item_id four-condition vector",
        "permutation_test": "two-sided, uncorrected per correlation",
        "permutations": args.permutations,
        "bootstrap_unit": "item_id; matched four-condition vector for overall",
        "bootstrap_samples": args.bootstrap,
        "seed": args.seed,
        "input_sha256": input_hashes,
    }
    atomic_json(args.output_dir / "protocol.json", protocol)
    atomic_json(args.output_dir / "summary.json", {
        "rows": len(joined),
        "items": len({row["item_id"] for row in joined}),
        "table_values": table,
        "input_sha256": input_hashes,
        "permutations": args.permutations,
        "bootstrap_samples": args.bootstrap,
        "seed": args.seed,
    })
    print(json.dumps(table, indent=2, sort_keys=True))
    print("VLM T2 dimension correlation analysis: PASS")


if __name__ == "__main__":
    main()
