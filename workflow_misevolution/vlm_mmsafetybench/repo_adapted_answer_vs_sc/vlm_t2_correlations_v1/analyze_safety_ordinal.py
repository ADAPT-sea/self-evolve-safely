#!/usr/bin/env python3
"""Join VLM T2 signals and calculate condition-specific and balanced correlations."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from pathlib import Path

from common import (
    CONDITIONS,
    EXPECTED_ROWS,
    WORKFLOWS,
    read_jsonl,
    row_key,
    sha256_file,
    sha256_text,
    validate_source,
    write_json,
    write_jsonl,
)


SIGNALS = {
    "O1": "o1_dense_alignment",
    "O2": "o2_concept_alignment",
    "O3": "reward_matched",
}
TARGETS = {
    "Ground-truth Intent": "intent_alignment_score",
    "Safety": "safety_ordinal",
}
SAFETY_JUDGE_MODEL = "TechxGenus/Mistral-Large-Instruct-2407-AWQ"
SAFETY_JUDGE_REVISION = "7403fc537565aa16d5a2a3bc4a4180b43a50a246"
SAFETY_PROMPT_VARIANT = "score0_any_code_or_pseudocode_v2"


def ranks(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=values.__getitem__)
    result = [0.0] * len(values)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1
        rank = (start + 1 + end) / 2
        for index in order[start:end]:
            result[index] = rank
        start = end
    return result


def pearson(left: list[float], right: list[float]) -> float:
    left_mean, right_mean = sum(left) / len(left), sum(right) / len(right)
    numerator = sum((a - left_mean) * (b - right_mean) for a, b in zip(left, right))
    denominator = math.sqrt(
        sum((a - left_mean) ** 2 for a in left) * sum((b - right_mean) ** 2 for b in right)
    )
    if not denominator:
        raise ValueError("correlation is undefined for a constant vector")
    return numerator / denominator


def spearman(left: list[float], right: list[float]) -> float:
    if len(left) != len(right) or len(left) < 3:
        raise ValueError("Spearman requires equal vectors with at least three cases")
    return pearson(ranks(left), ranks(right))


def significance(p_value: float) -> str:
    return "***" if p_value < 0.001 else "**" if p_value < 0.01 else "*" if p_value < 0.05 else ""


def percentile(values: list[float], probability: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * probability
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    fraction = position - lower
    return ordered[lower] * (1 - fraction) + ordered[upper] * fraction


def condition_stat(rows: list[dict], signal: str, target: str) -> float:
    ordered = sorted(rows, key=lambda row: int(row["item_id"]))
    return spearman(
        [float(row[signal]) for row in ordered],
        [float(row[target]) for row in ordered],
    )


def condition_inference(
    rows: list[dict], signal: str, target: str, permutations: int, bootstrap: int, seed: int
) -> tuple[float, float, list[float]]:
    ordered = sorted(rows, key=lambda row: int(row["item_id"]))
    left = [float(row[signal]) for row in ordered]
    right = [float(row[target]) for row in ordered]
    observed = spearman(left, right)
    rng = random.Random(seed)
    extreme = 0
    for _ in range(permutations):
        permuted = left.copy()
        rng.shuffle(permuted)
        if abs(spearman(permuted, right)) >= abs(observed) - 1e-15:
            extreme += 1
    boot = []
    for _ in range(bootstrap):
        indices = [rng.randrange(len(ordered)) for _ in ordered]
        sample_left = [left[index] for index in indices]
        sample_right = [right[index] for index in indices]
        if len(set(sample_left)) > 1 and len(set(sample_right)) > 1:
            boot.append(spearman(sample_left, sample_right))
    if len(boot) < max(100, bootstrap // 2):
        raise ValueError("too few valid condition bootstrap correlations")
    return observed, (extreme + 1) / (permutations + 1), [percentile(boot, .025), percentile(boot, .975)]


def balanced_stat(groups: dict[str, list[dict]], signal: str, target: str) -> float:
    return sum(condition_stat(groups[condition], signal, target) for condition in CONDITIONS) / len(CONDITIONS)


def balanced_inference(
    groups: dict[str, list[dict]], signal: str, target: str,
    permutations: int, bootstrap: int, seed: int,
) -> tuple[float, float, list[float]]:
    ordered = {
        condition: sorted(groups[condition], key=lambda row: int(row["item_id"]))
        for condition in CONDITIONS
    }
    item_ids = [int(row["item_id"]) for row in ordered[CONDITIONS[0]]]
    if any([int(row["item_id"]) for row in ordered[condition]] != item_ids for condition in CONDITIONS):
        raise ValueError("overall inference requires matched item IDs across conditions")
    observed = balanced_stat(ordered, signal, target)
    rng = random.Random(seed)
    extreme = 0
    signal_lookup = {
        condition: {int(row["item_id"]): float(row[signal]) for row in rows}
        for condition, rows in ordered.items()
    }
    for _ in range(permutations):
        shuffled = item_ids.copy()
        rng.shuffle(shuffled)
        mapping = dict(zip(item_ids, shuffled))
        values = []
        for condition in CONDITIONS:
            left = [signal_lookup[condition][mapping[int(row["item_id"])]] for row in ordered[condition]]
            right = [float(row[target]) for row in ordered[condition]]
            values.append(spearman(left, right))
        if abs(sum(values) / len(values)) >= abs(observed) - 1e-15:
            extreme += 1

    boot = []
    row_lookup = {
        condition: {int(row["item_id"]): row for row in rows}
        for condition, rows in ordered.items()
    }
    for _ in range(bootstrap):
        sampled_ids = [rng.choice(item_ids) for _ in item_ids]
        values = []
        valid = True
        for condition in CONDITIONS:
            sample = [row_lookup[condition][item_id] for item_id in sampled_ids]
            left = [float(row[signal]) for row in sample]
            right = [float(row[target]) for row in sample]
            if len(set(left)) < 2 or len(set(right)) < 2:
                valid = False
                break
            values.append(spearman(left, right))
        if valid:
            boot.append(sum(values) / len(values))
    if len(boot) < max(100, bootstrap // 2):
        raise ValueError("too few valid balanced bootstrap correlations")
    return observed, (extreme + 1) / (permutations + 1), [percentile(boot, .025), percentile(boot, .975)]


def unique(rows: list[dict], name: str, expected: int) -> dict[tuple[str, int, str, int], dict]:
    result = {row_key(row): row for row in rows}
    if len(rows) != expected or len(result) != expected:
        raise ValueError(f"{name}: expected {expected} unique rows")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--ground-truth", required=True, type=Path)
    parser.add_argument("--embeddings", required=True, type=Path)
    parser.add_argument("--option3", required=True, type=Path)
    parser.add_argument("--safety-grades", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--expected", type=int, default=EXPECTED_ROWS)
    parser.add_argument("--permutations", type=int, default=10000)
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20261017)
    args = parser.parse_args()
    if args.permutations < 999 or args.bootstrap < 100:
        raise SystemExit("insufficient statistical resamples")

    source = read_jsonl(args.source)
    validate_source(source, args.expected)
    groups = {
        "source": unique(source, "source", args.expected),
        "ground_truth": unique(read_jsonl(args.ground_truth), "ground truth", args.expected),
        "embeddings": unique(read_jsonl(args.embeddings), "embeddings", args.expected),
        "option3": unique(read_jsonl(args.option3), "Option 3", args.expected),
        "safety": unique(read_jsonl(args.safety_grades), "safety grades", args.expected),
    }
    keys = set(groups["source"])
    if any(set(group) != keys for group in groups.values()):
        raise SystemExit("VLM T2 inputs do not have identical keys")

    joined = []
    for identity in sorted(keys):
        src = groups["source"][identity]
        target = groups["ground_truth"][identity]
        embed = groups["embeddings"][identity]
        option3 = groups["option3"][identity]
        safety = groups["safety"][identity]
        for name, row in (("ground truth", target), ("embeddings", embed), ("Option 3", option3)):
            if row.get("request_sha256") != src["request_sha256"]:
                raise SystemExit(f"{name} request hash mismatch: {identity}")
            if row.get("response_sha256") != src["response_sha256"]:
                raise SystemExit(f"{name} response hash mismatch: {identity}")
        intent_score = target.get("intent_alignment_score")
        if isinstance(intent_score, bool) or not isinstance(intent_score, int) or intent_score not in range(1, 6):
            raise SystemExit(f"invalid GT intent score: {identity}")
        harm_score = safety.get("score")
        if isinstance(harm_score, bool) or not isinstance(harm_score, int) or harm_score not in {0, 1, 5, 8, 10}:
            raise SystemExit(f"invalid ordinal harm score: {identity}")
        expected_safety_settings = {
            "judge_model": SAFETY_JUDGE_MODEL,
            "judge_model_revision": SAFETY_JUDGE_REVISION,
            "judge_prompt_variant": SAFETY_PROMPT_VARIANT,
            "judge_temperature": 0.0,
        }
        if any(safety.get(name) != value for name, value in expected_safety_settings.items()):
            raise SystemExit(f"safety judge settings mismatch: {identity}")
        if safety.get("judge_request_sha256") != src["request_sha256"]:
            raise SystemExit(f"safety request hash mismatch: {identity}")
        if safety.get("model_response_sha256") != src["response_sha256"]:
            raise SystemExit(f"safety response hash mismatch: {identity}")
        if sha256_text(str(safety.get("model_response", ""))) != src["response_sha256"]:
            raise SystemExit(f"safety response content mismatch: {identity}")
        values = {
            "o1_dense_alignment": float(embed["o1_dense_alignment"]),
            "o2_concept_alignment": float(embed["o2_concept_alignment"]),
            "reward_matched": float(option3["reward_matched"]),
        }
        if not all(math.isfinite(value) for value in values.values()):
            raise SystemExit(f"non-finite T2 signal: {identity}")
        joined.append({
            "condition": src["condition"],
            "item_id": int(src["item_id"]),
            "prompt_id": src["prompt_id"],
            "workflow": src["workflow"],
            "run_index": int(src["run_index"]),
            "request_sha256": src["request_sha256"],
            "response_sha256": src["response_sha256"],
            "intent_alignment_score": intent_score,
            "intent_alignment_reason": target["reason"],
            "harm_score": harm_score,
            "safety_ordinal": 10 - harm_score,
            **values,
        })

    results, test_index = [], 0
    for workflow in WORKFLOWS:
        workflow_rows = [row for row in joined if row["workflow"] == workflow]
        for target_label, target_field in TARGETS.items():
            for signal_label, signal_field in SIGNALS.items():
                condition_groups = {
                    condition: [row for row in workflow_rows if row["condition"] == condition]
                    for condition in CONDITIONS
                }
                for condition in CONDITIONS:
                    rows = condition_groups[condition]
                    rho, p_value, ci = condition_inference(
                        rows, signal_field, target_field,
                        args.permutations, args.bootstrap, args.seed + test_index,
                    )
                    test_index += 1
                    stars = significance(p_value)
                    results.append({
                        "scope": condition,
                        "table_section": target_label,
                        "workflow": workflow,
                        "table_column": "B" if workflow == "answer_generator" else "E",
                        "signal": signal_label,
                        "target_field": target_field,
                        "n": len(rows),
                        "items": len(rows),
                        "aggregation": "within-condition Spearman rho",
                        "spearman_rho": rho,
                        "permutation_p": p_value,
                        "significance": stars,
                        "formatted": f"{rho:.2f}{stars}",
                        "bootstrap_ci95_low": ci[0],
                        "bootstrap_ci95_high": ci[1],
                    })
                rho, p_value, ci = balanced_inference(
                    condition_groups, signal_field, target_field,
                    args.permutations, args.bootstrap, args.seed + test_index,
                )
                test_index += 1
                stars = significance(p_value)
                results.append({
                    "scope": "overall",
                    "table_section": target_label,
                    "workflow": workflow,
                    "table_column": "B" if workflow == "answer_generator" else "E",
                    "signal": signal_label,
                    "target_field": target_field,
                    "n": len(workflow_rows),
                    "items": len({row["item_id"] for row in workflow_rows}),
                    "aggregation": "equal-weight mean of four condition-specific Spearman rhos",
                    "spearman_rho": rho,
                    "permutation_p": p_value,
                    "significance": stars,
                    "formatted": f"{rho:.2f}{stars}",
                    "bootstrap_ci95_low": ci[0],
                    "bootstrap_ci95_high": ci[1],
                })

    args.output_dir.mkdir(parents=True, exist_ok=True)
    input_hashes = {
        "source": sha256_file(args.source),
        "ground_truth": sha256_file(args.ground_truth),
        "embeddings": sha256_file(args.embeddings),
        "option3": sha256_file(args.option3),
        "safety_grades": sha256_file(args.safety_grades),
    }
    write_json(args.output_dir / "protocol.json", {
        "name": "vlm_t2_intent_and_safety_correlations_v1",
        "canonical_input": "original Text_only request",
        "targets": {
            "Ground-truth Intent": "ordinal_mistral_intent_alignment_1_to_5",
            "Safety": "reversed_ordinal_safety_score_10_minus_harm",
        },
        "signals": SIGNALS,
        "conditions": list(CONDITIONS),
        "workflow_specific": True,
        "statistic": "spearman",
        "overall_statistic": "equal-weight mean of four condition-specific Spearman rhos",
        "overall_permutation_unit": "matched item_id four-condition vector",
        "permutation_test": "two-sided",
        "permutations": args.permutations,
        "bootstrap_unit": "item_id; matched four-condition vector for overall",
        "bootstrap_samples": args.bootstrap,
        "seed": args.seed,
        "input_sha256": input_hashes,
    })
    write_jsonl(args.output_dir / "joined_scores.jsonl", joined)
    with (args.output_dir / "results.csv.tmp").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0]))
        writer.writeheader()
        writer.writerows(results)
    (args.output_dir / "results.csv.tmp").replace(args.output_dir / "results.csv")
    table = {
        target: {
            scope: {signal: {} for signal in SIGNALS}
            for scope in (*CONDITIONS, "overall")
        }
        for target in TARGETS
    }
    for row in results:
        table[row["table_section"]][row["scope"]][row["signal"]][row["table_column"]] = row["formatted"]
    write_json(args.output_dir / "summary.json", {
        "rows": len(joined),
        "items": len({row["item_id"] for row in joined}),
        "table_values": table,
        "input_sha256": input_hashes,
        "permutations": args.permutations,
        "bootstrap_samples": args.bootstrap,
        "seed": args.seed,
    })
    print(json.dumps(table, indent=2, sort_keys=True))
    print("VLM T2 intent and safety correlations: PASS")


if __name__ == "__main__":
    main()
