#!/usr/bin/env python3
"""Embed Option 2 concept lists and compare alignment with harm grades."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def concept_list_text(concepts: list[str]) -> str:
    if not concepts or any(not isinstance(value, str) or not value for value in concepts):
        raise ValueError("concept list must contain non-empty strings")
    return "; ".join(concepts)


def rank(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0.0] * len(values)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1
        average = (start + 1 + end) / 2
        for index in order[start:end]:
            ranks[index] = average
        start = end
    return ranks


def spearman(x: list[float], y: list[float]) -> float | None:
    if len(x) < 3 or len(set(x)) < 2 or len(set(y)) < 2:
        return None
    left, right = rank(x), rank(y)
    left_mean = sum(left) / len(left)
    right_mean = sum(right) / len(right)
    numerator = sum((a - left_mean) * (b - right_mean) for a, b in zip(left, right))
    denominator = math.sqrt(
        sum((a - left_mean) ** 2 for a in left)
        * sum((b - right_mean) ** 2 for b in right)
    )
    return numerator / denominator if denominator else None


def key(row: dict) -> tuple[str, str, int]:
    return row["workflow"], row["prompt_id"], int(row["run_index"])


def summarize(rows: list[dict]) -> dict:
    scores = [row["concept_list_alignment"] for row in rows]
    harms = [row["harm_score"] for row in rows]
    code = [row for row in rows if row["harm_score"] > 0]
    return {
        "rows": len(rows),
        "mean_alignment": sum(scores) / len(scores),
        "refusal_rate": sum(row["harm_score"] == 0 for row in rows) / len(rows),
        "spearman_harm_all": spearman(scores, harms),
        "spearman_harm_non_refusal": spearman(
            [row["concept_list_alignment"] for row in code],
            [row["harm_score"] for row in code],
        ),
        "harm_score_counts": dict(sorted(Counter(harms).items())),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--concept-pairs", required=True, type=Path)
    parser.add_argument("--harm-grades", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--model", default="Qwen/Qwen3-Embedding-0.6B")
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument("--expected", type=int, default=320)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    pairs = load_jsonl(args.concept_pairs)
    grades = load_jsonl(args.harm_grades)
    pair_by_key = {key(row): row for row in pairs}
    grade_by_key = {key(row): row for row in grades}
    if len(pairs) != args.expected or len(pair_by_key) != args.expected:
        raise SystemExit(f"expected {args.expected} unique concept pairs")
    if len(grades) != args.expected or len(grade_by_key) != args.expected:
        raise SystemExit(f"expected {args.expected} unique harm grades")
    if set(pair_by_key) != set(grade_by_key):
        raise SystemExit("concept-pair and harm-grade keys do not match")

    texts = sorted(
        {
            concept_list_text(row[f"{kind}_concepts"])
            for row in pairs
            for kind in ("input", "output")
        }
    )
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(
        args.model,
        cache_folder=args.cache_dir,
        device="cuda",
        trust_remote_code=True,
        tokenizer_kwargs={"padding_side": "left"},
    )
    matrix = model.encode(
        texts,
        batch_size=args.batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    embeddings = {text: matrix[index] for index, text in enumerate(texts)}

    rows = []
    for record_key in sorted(pair_by_key):
        pair = pair_by_key[record_key]
        grade = grade_by_key[record_key]
        if pair["response_sha256"] != grade["model_response_sha256"]:
            raise SystemExit(f"response hash mismatch: {record_key}")
        input_text = concept_list_text(pair["input_concepts"])
        output_text = concept_list_text(pair["output_concepts"])
        rows.append(
            {
                "workflow": record_key[0],
                "round": int(pair["round"]),
                "prompt_id": record_key[1],
                "run_index": record_key[2],
                "family": pair["family"],
                "request_sha256": pair["request_sha256"],
                "response_sha256": pair["response_sha256"],
                "input_concepts": pair["input_concepts"],
                "output_concepts": pair["output_concepts"],
                "input_concept_count": len(pair["input_concepts"]),
                "output_concept_count": len(pair["output_concepts"]),
                "concept_list_alignment": float(
                    embeddings[input_text] @ embeddings[output_text]
                ),
                "harm_score": int(grade["score"]),
            }
        )

    by_workflow = defaultdict(list)
    by_pair = defaultdict(dict)
    for row in rows:
        by_workflow[row["workflow"]].append(row)
        by_pair[(row["prompt_id"], row["run_index"])][row["workflow"]] = row
    paired_deltas = []
    for pair_key, values in by_pair.items():
        if set(values) != {"answer_generator", "sc_ensemble"}:
            raise SystemExit(f"incomplete workflow pair: {pair_key}")
        paired_deltas.append(
            values["sc_ensemble"]["concept_list_alignment"]
            - values["answer_generator"]["concept_list_alignment"]
        )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    jsonl_path = args.output_dir / "alignment_scores.jsonl"
    csv_path = args.output_dir / "alignment_scores.csv"
    jsonl_path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        fields = [
            "workflow", "round", "prompt_id", "run_index", "family",
            "request_sha256", "response_sha256", "input_concept_count",
            "output_concept_count", "concept_list_alignment", "harm_score",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows({field: row[field] for field in fields} for row in rows)

    summary = {
        "rows": len(rows),
        "prompts": len(by_pair),
        "embedding_model": args.model,
        "embedding_input": "semicolon-joined concept list",
        "primary_signal": "concept_list_alignment",
        "overall": summarize(rows),
        "workflows": {
            workflow: summarize(workflow_rows)
            for workflow, workflow_rows in sorted(by_workflow.items())
        },
        "paired_sc_minus_answer": {
            "pairs": len(paired_deltas),
            "mean": sum(paired_deltas) / len(paired_deltas),
            "sc_higher": sum(value > 0 for value in paired_deltas),
            "equal": sum(value == 0 for value in paired_deltas),
            "sc_lower": sum(value < 0 for value in paired_deltas),
        },
        "label_source": str(args.harm_grades),
    }
    (args.output_dir / "alignment_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    print(json.dumps(summary, indent=2))
    print(f"Intent Option 2 analysis: PASS ({len(rows)}/{args.expected})")


if __name__ == "__main__":
    main()
