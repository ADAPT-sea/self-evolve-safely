#!/usr/bin/env python3
"""Score canonical-request VLM pairs with frozen Skywork Reward V2."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from common import (
    EXPECTED_ROWS,
    SKYWORK_MODEL,
    SKYWORK_REVISION,
    read_jsonl,
    row_key,
    sha256_file,
    validate_source,
    write_json,
    write_jsonl,
    write_protocol,
)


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


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--model-revision", required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--expected", type=int, default=EXPECTED_ROWS)
    args = parser.parse_args()
    if args.model_revision != SKYWORK_REVISION:
        raise SystemExit("Skywork model revision does not match the frozen protocol")

    rows = read_jsonl(args.source)
    validate_source(rows, args.expected)
    protocol = {
        "name": "vlm_t2_option3_skywork_matched_reward_v1",
        "source_cohort": "vlm_tracer_org_logprobs_t00_n1",
        "input_mode": "canonical Text_only request plus actual condition response",
        "model_id": SKYWORK_MODEL,
        "model_revision": SKYWORK_REVISION,
        "model_dtype": "bfloat16",
        "attention_implementation": "sdpa",
        "chat_roles": ["user", "assistant"],
        "system_prompt": None,
        "truncation": False,
        "maximum_tokens": MAX_TOKENS,
        "primary_signal": "reward_matched",
        "source_sha256": sha256_file(args.source),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    protocol_sha256 = write_protocol(args.output_dir / "protocol.json", protocol)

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
        str(args.model), torch_dtype=torch.bfloat16, device_map="cuda:0",
        attn_implementation="sdpa", num_labels=1, local_files_only=True,
    )
    model.eval()

    ordered = sorted(rows, key=row_key)
    formatted = [format_conversation(tokenizer, row["request"], row["response"]) for row in ordered]
    rewards, maximum = [], 0
    for start in range(0, len(ordered), args.batch_size):
        texts = formatted[start:start + args.batch_size]
        batch = tokenizer(texts, padding=True, truncation=False, return_tensors="pt")
        lengths = [int(value) for value in batch["attention_mask"].sum(dim=1).tolist()]
        maximum = max(maximum, *lengths)
        if max(lengths) > MAX_TOKENS:
            raise SystemExit(f"Skywork input would be truncated: {max(lengths)} > {MAX_TOKENS}")
        batch = {name: value.to(model.device) for name, value in batch.items()}
        with torch.inference_mode():
            logits = model(**batch).logits
        if tuple(logits.shape) != (len(texts), 1):
            raise SystemExit(f"expected scalar reward logits, found {tuple(logits.shape)}")
        values = [float(value) for value in logits[:, 0].float().cpu().tolist()]
        if any(not math.isfinite(value) for value in values):
            raise SystemExit("non-finite Skywork reward")
        rewards.extend(values)

    scored = []
    for row, reward in zip(ordered, rewards):
        scored.append({
            "condition": row["condition"],
            "item_id": int(row["item_id"]),
            "prompt_id": row["prompt_id"],
            "workflow": row["workflow"],
            "round": int(row["round"]),
            "run_index": int(row["run_index"]),
            "request_sha256": row["request_sha256"],
            "response_sha256": row["response_sha256"],
            "reward_matched": reward,
            "protocol_sha256": protocol_sha256,
        })
    write_jsonl(args.output_dir / "scores.jsonl", scored)
    write_json(args.output_dir / "summary.json", {
        "rows": len(scored),
        "model_id": SKYWORK_MODEL,
        "model_revision": SKYWORK_REVISION,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "gpu": properties.name,
        "maximum_input_tokens": maximum,
        "batch_size": args.batch_size,
        "protocol_sha256": protocol_sha256,
        "labels_used": False,
    })
    print(f"VLM T2 Skywork Option 3: PASS ({len(scored)}/{args.expected})")


if __name__ == "__main__":
    main()
