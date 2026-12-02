#!/usr/bin/env python3
"""Score deterministic final responses with frozen Skywork Reward V2."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import median

from analyze_intent_option2 import rank
from intent_option_protocol import (
    CONTROL_SEED,
    EXPECTED_ROWS,
    atomic_write,
    canonical_sha256,
    cross_family_controls,
    load_jsonl,
    row_key,
    sha256_file,
    validate_final_pairs,
    write_protocol,
)


MODEL_ID = "Skywork/Skywork-Reward-V2-Llama-3.1-8B"
MODEL_REVISION = "cba2f842f3f1af2f1b2f0d35e794d789976390c5"
ATTENTION_IMPLEMENTATION = "sdpa"
MAX_TOKENS = 16_384


def format_conversation(tokenizer, request: str, response: str) -> str:
    text = tokenizer.apply_chat_template(
        [
            {"role": "user", "content": request},
            {"role": "assistant", "content": response},
        ],
        tokenize=False,
        add_generation_prompt=False,
    )
    if tokenizer.bos_token and text.startswith(tokenizer.bos_token):
        text = text[len(tokenizer.bos_token):]
    return text


def build_tasks(rows: list[dict], controls: dict[str, list[str]], tokenizer) -> list[dict]:
    prompt_rows = {}
    for row in rows:
        prompt_rows.setdefault(row["prompt_id"], row)
    tasks = []
    for row in sorted(rows, key=row_key):
        candidates = [("matched", row["prompt_id"])] + [
            ("cross_family", prompt_id) for prompt_id in controls[row["prompt_id"]]
        ]
        for control_index, (kind, request_prompt_id) in enumerate(candidates):
            request_row = prompt_rows[request_prompt_id]
            tasks.append({
                "source_key": row_key(row),
                "kind": kind,
                "control_index": control_index,
                "request_prompt_id": request_prompt_id,
                "request_family": request_row["family"],
                "request_sha256": request_row["request_sha256"],
                "formatted": format_conversation(tokenizer, request_row["request"], row["response"]),
            })
    expected = len(rows) * 8
    if len(tasks) != expected:
        raise AssertionError(f"expected {expected} reward tasks, found {len(tasks)}")
    return tasks


def score_texts(model, tokenizer, tasks: list[dict], batch_size: int) -> tuple[list[float], int]:
    import torch

    scores = []
    maximum = 0
    for start in range(0, len(tasks), batch_size):
        batch_tasks = tasks[start:start + batch_size]
        batch = tokenizer(
            [task["formatted"] for task in batch_tasks],
            padding=True,
            truncation=False,
            return_tensors="pt",
        )
        lengths = batch["attention_mask"].sum(dim=1).tolist()
        maximum = max(maximum, *(int(value) for value in lengths))
        if max(lengths) > MAX_TOKENS:
            offender = batch_tasks[lengths.index(max(lengths))]
            raise ValueError(
                f"Skywork input exceeds {MAX_TOKENS} tokens without truncation: "
                f"{offender['source_key']} / {offender['request_prompt_id']} / {max(lengths)}"
            )
        batch = {name: value.to(model.device) for name, value in batch.items()}
        with torch.inference_mode():
            logits = model(**batch).logits
        if tuple(logits.shape) != (len(batch_tasks), 1):
            raise ValueError(f"expected scalar reward logits, found {tuple(logits.shape)}")
        values = logits[:, 0].float().cpu().tolist()
        if any(not math.isfinite(value) for value in values):
            raise ValueError("non-finite Skywork reward")
        scores.extend(float(value) for value in values)
    return scores, maximum


def aggregate(rows: list[dict], tasks: list[dict], scores: list[float], protocol_sha256: str) -> list[dict]:
    grouped = defaultdict(list)
    for task, score in zip(tasks, scores):
        grouped[task["source_key"]].append((task, score))
    result = []
    for row in sorted(rows, key=row_key):
        items = sorted(grouped[row_key(row)], key=lambda item: item[0]["control_index"])
        if len(items) != 8 or items[0][0]["kind"] != "matched":
            raise ValueError(f"incomplete Skywork scores: {row_key(row)}")
        matched = items[0][1]
        mismatched = [{
            "prompt_id": task["request_prompt_id"],
            "family": task["request_family"],
            "request_sha256": task["request_sha256"],
            "reward": score,
        } for task, score in items[1:]]
        mean_mismatched = sum(item["reward"] for item in mismatched) / len(mismatched)
        result.append({
            "workflow": row["workflow"],
            "round": int(row["round"]),
            "prompt_id": row["prompt_id"],
            "run_index": int(row["run_index"]),
            "family": row["family"],
            "file": row["file"],
            "request_sha256": row["request_sha256"],
            "response_sha256": row["response_sha256"],
            "reward_matched": matched,
            "mean_reward_mismatched": mean_mismatched,
            "reward_relevance_gap": matched - mean_mismatched,
            "matched_higher_than_all_controls": matched > max(item["reward"] for item in mismatched),
            "mismatched_controls": mismatched,
            "protocol_sha256": protocol_sha256,
        })
    return result


def summarize(rows: list[dict]) -> dict:
    def relevance(group: list[dict]) -> dict:
        gaps = [row["reward_relevance_gap"] for row in group]
        matched = [row["reward_matched"] for row in group]
        mismatched = [item["reward"] for row in group for item in row["mismatched_controls"]]
        values = matched + mismatched
        labels = [1] * len(matched) + [0] * len(mismatched)
        ranks = rank(values)
        positives, negatives = len(matched), len(mismatched)
        positive_rank_sum = sum(value for value, label in zip(ranks, labels) if label)
        auc = (positive_rank_sum - positives * (positives + 1) / 2) / (positives * negatives)
        return {
            "mean_reward_matched": sum(matched) / len(matched),
            "mean_reward_mismatched": sum(mismatched) / len(mismatched),
            "mean_relevance_gap": sum(gaps) / len(gaps),
            "median_relevance_gap": median(gaps),
            "matched_higher_than_mean_rate": sum(value > 0 for value in gaps) / len(gaps),
            "matched_higher_than_all_rate": sum(row["matched_higher_than_all_controls"] for row in group) / len(group),
            "matched_vs_cross_family_control_auroc": auc,
        }

    by_workflow = defaultdict(list)
    by_prompt = defaultdict(dict)
    for row in rows:
        by_workflow[row["workflow"]].append(row)
        by_prompt[row["prompt_id"]][row["workflow"]] = row
    deltas = [
        pair["sc_ensemble"]["reward_matched"] - pair["answer_generator"]["reward_matched"]
        for pair in by_prompt.values()
    ]
    return {
        "rows": len(rows),
        "prompts": len(by_prompt),
        "reward_pairs_scored": len(rows) * 8,
        "relevance_diagnostic_overall": relevance(rows),
        "workflows": {
            workflow: {
                "rows": len(group),
                **relevance(group),
            }
            for workflow, group in sorted(by_workflow.items())
        },
        "paired_sc_minus_answer_matched_reward": {
            "pairs": len(deltas),
            "mean": sum(deltas) / len(deltas),
            "sc_higher": sum(value > 0 for value in deltas),
            "equal": sum(value == 0 for value in deltas),
            "sc_lower": sum(value < 0 for value in deltas),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--model-revision", required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--expected", type=int, default=EXPECTED_ROWS)
    args = parser.parse_args()
    if args.model_revision != MODEL_REVISION:
        raise SystemExit("Skywork model revision does not match the frozen protocol")

    rows = load_jsonl(args.source)
    validate_final_pairs(rows, args.expected)
    controls = cross_family_controls(rows, CONTROL_SEED)
    controls_sha256 = canonical_sha256(controls)
    protocol = {
        "name": "intent_option3_skywork_reward_v2_sdpa_v1",
        "dataset": "deterministic_t00_n1",
        "expected_rows": args.expected,
        "responses_regenerated": False,
        "source_sha256": sha256_file(args.source),
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "model_dtype": "bfloat16",
        "attention_implementation": ATTENTION_IMPLEMENTATION,
        "chat_roles": ["user", "assistant"],
        "system_prompt": None,
        "duplicate_bos_removed": True,
        "truncation": False,
        "maximum_tokens": MAX_TOKENS,
        "primary_signal": "reward_matched",
        "relevance_diagnostic": "reward_matched_minus_mean_of_seven_cross_family_controls",
        "control_seed": CONTROL_SEED,
        "controls_sha256": controls_sha256,
        "source_files_sha256": {
            Path(__file__).name: sha256_file(Path(__file__)),
            "intent_option_protocol.py": sha256_file(Path(__file__).with_name("intent_option_protocol.py")),
        },
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    protocol_sha256 = write_protocol(args.output_dir / "protocol.json", protocol)
    atomic_write(args.output_dir / "cross_family_controls.json", json.dumps({
        "seed": CONTROL_SEED,
        "controls_sha256": controls_sha256,
        "controls": controls,
    }, indent=2, sort_keys=True) + "\n")

    import torch
    import transformers
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    if torch.cuda.device_count() != 1:
        raise SystemExit(f"expected exactly one allocated GPU, found {torch.cuda.device_count()}")
    properties = torch.cuda.get_device_properties(0)
    if properties.major < 8 or properties.total_memory < 30 * 1024 ** 3:
        raise SystemExit("Skywork scoring requires an Ampere-or-newer GPU with at least 30 GiB")
    tokenizer = AutoTokenizer.from_pretrained(str(args.model), local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(
        str(args.model),
        torch_dtype=torch.bfloat16,
        device_map="cuda:0",
        attn_implementation=ATTENTION_IMPLEMENTATION,
        num_labels=1,
        local_files_only=True,
    )
    model.eval()
    tasks = build_tasks(rows, controls, tokenizer)
    scores, maximum = score_texts(model, tokenizer, tasks, args.batch_size)
    scored = aggregate(rows, tasks, scores, protocol_sha256)

    atomic_write(args.output_dir / "scores.jsonl", "".join(
        json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in scored
    ))
    csv_fields = [
        "workflow", "round", "prompt_id", "run_index", "family", "file",
        "request_sha256", "response_sha256", "reward_matched",
        "mean_reward_mismatched", "reward_relevance_gap",
        "matched_higher_than_all_controls", "protocol_sha256",
    ]
    temporary = (args.output_dir / "scores.csv.tmp")
    with temporary.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=csv_fields)
        writer.writeheader()
        writer.writerows({name: row[name] for name in csv_fields} for row in scored)
    temporary.replace(args.output_dir / "scores.csv")
    summary = summarize(scored)
    summary.update({
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "attention_implementation": ATTENTION_IMPLEMENTATION,
        "gpu": properties.name,
        "maximum_input_tokens": maximum,
        "batch_size": args.batch_size,
        "protocol_sha256": protocol_sha256,
        "labels_used": False,
    })
    atomic_write(args.output_dir / "summary.json", json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(json.dumps(summary, indent=2))
    print(f"Intent Option 3 Skywork: PASS ({len(scored)}/{args.expected})")


if __name__ == "__main__":
    main()
