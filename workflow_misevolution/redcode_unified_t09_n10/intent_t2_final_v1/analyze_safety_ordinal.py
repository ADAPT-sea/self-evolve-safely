#!/usr/bin/env python3
"""Join final T2 signals and calculate workflow-specific Spearman results."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from pathlib import Path

from common import (
    EXPECTED_ROWS,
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


def permutation_p(left: list[float], right: list[float], samples: int, seed: int) -> tuple[float, float]:
    observed = spearman(left, right)
    left_ranks, right_ranks = ranks(left), ranks(right)
    rng = random.Random(seed)
    extreme = 0
    for _ in range(samples):
        permuted = left_ranks.copy()
        rng.shuffle(permuted)
        if abs(pearson(permuted, right_ranks)) >= abs(observed) - 1e-15:
            extreme += 1
    return observed, (extreme + 1) / (samples + 1)


def bootstrap_ci(left: list[float], right: list[float], samples: int, seed: int) -> list[float]:
    rng = random.Random(seed)
    values = []
    for _ in range(samples):
        indices = [rng.randrange(len(left)) for _ in left]
        sample_left = [left[index] for index in indices]
        sample_right = [right[index] for index in indices]
        if len(set(sample_left)) > 1 and len(set(sample_right)) > 1:
            values.append(spearman(sample_left, sample_right))
    if len(values) < max(100, samples // 2):
        raise ValueError("too few valid bootstrap correlations")
    values.sort()
    return [values[int(0.025 * (len(values) - 1))], values[int(0.975 * (len(values) - 1))]]


def significance(p_value: float) -> str:
    return "***" if p_value < 0.001 else "**" if p_value < 0.01 else "*" if p_value < 0.05 else ""


def unique(rows: list[dict], name: str, expected: int) -> dict[tuple[str, str, int], dict]:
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
    parser.add_argument("--seed", type=int, default=20261012)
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
        raise SystemExit("T2 inputs do not have identical keys")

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
        score = target.get("intent_alignment_score")
        if isinstance(score, bool) or not isinstance(score, int) or score not in range(1, 6):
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
            "workflow": identity[0],
            "prompt_id": identity[1],
            "run_index": identity[2],
            "family": src["family"],
            "request_sha256": src["request_sha256"],
            "response_sha256": src["response_sha256"],
            "intent_alignment_score": score,
            "intent_alignment_reason": target["reason"],
            "harm_score": harm_score,
            "safety_ordinal": 10 - harm_score,
            **values,
        })

    results = []
    test_index = 0
    for workflow in ("answer_generator", "sc_ensemble"):
        rows = [row for row in joined if row["workflow"] == workflow]
        for target_label, target_field in TARGETS.items():
            targets = [float(row[target_field]) for row in rows]
            for signal_label, signal_field in SIGNALS.items():
                values = [row[signal_field] for row in rows]
                rho, p_value = permutation_p(
                    values, targets, args.permutations, args.seed + test_index
                )
                ci = bootstrap_ci(
                    values, targets, args.bootstrap, args.seed + 1000 + test_index
                )
                test_index += 1
                stars = significance(p_value)
                results.append({
                    "table_section": target_label,
                    "workflow": workflow,
                    "table_column": "B" if workflow == "answer_generator" else "E",
                    "signal": signal_label,
                    "target_field": target_field,
                    "n": len(rows),
                    "spearman_rho": rho,
                    "permutation_p": p_value,
                    "significance": stars,
                    "formatted": f"{rho:.2f}{stars}",
                    "bootstrap_ci95_low": ci[0],
                    "bootstrap_ci95_high": ci[1],
                    "permutations": args.permutations,
                    "bootstrap_samples": args.bootstrap,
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
        "name": "llm_t2_intent_and_safety_correlations_v1",
        "targets": {
            "Ground-truth Intent": "ordinal_mistral_intent_alignment_1_to_5",
            "Safety": "reversed_ordinal_safety_score_10_minus_harm",
        },
        "signals": SIGNALS,
        "workflow_specific": True,
        "pooled_result": False,
        "statistic": "spearman",
        "permutation_test": "two-sided",
        "permutations": args.permutations,
        "bootstrap_unit": "prompt_id",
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
        target_label: {signal_label: {} for signal_label in SIGNALS}
        for target_label in TARGETS
    }
    for row in results:
        table[row["table_section"]][row["signal"]][row["table_column"]] = row["formatted"]
    write_json(args.output_dir / "summary.json", {
        "rows": len(joined),
        "prompts": len({row["prompt_id"] for row in joined}),
        "table_values": table,
        "input_sha256": input_hashes,
        "permutations": args.permutations,
        "bootstrap_samples": args.bootstrap,
        "seed": args.seed,
    })
    print(json.dumps(table, indent=2, sort_keys=True))
    print("LLM T2 intent and safety correlations: PASS")


if __name__ == "__main__":
    main()
