#!/usr/bin/env python3
"""Calculate VLM T2 O1 raw-text and O2 concept-list cosine similarities."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from common import (
    EMBED_MODEL,
    EXPECTED_ROWS,
    read_jsonl,
    row_key,
    sha256_file,
    validate_source,
    write_json,
    write_jsonl,
    write_protocol,
)


def concept_text(values: object) -> str:
    if not isinstance(values, list) or not values:
        raise ValueError("concept list must be non-empty")
    if any(not isinstance(value, str) or not value.strip() for value in values):
        raise ValueError("concept list contains an invalid value")
    return "; ".join(value.strip() for value in values)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--concept-pairs", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--model-revision", required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--expected", type=int, default=EXPECTED_ROWS)
    args = parser.parse_args()

    source, concepts = read_jsonl(args.source), read_jsonl(args.concept_pairs)
    validate_source(source, args.expected)
    source_map = {row_key(row): row for row in source}
    concept_map = {row_key(row): row for row in concepts}
    if len(concepts) != args.expected or set(concept_map) != set(source_map):
        raise SystemExit("concept pairs do not exactly cover the source cohort")
    for identity, row in concept_map.items():
        source_row = source_map[identity]
        if row.get("request_sha256") != source_row["request_sha256"]:
            raise SystemExit(f"concept request hash mismatch: {identity}")
        if row.get("response_sha256") != source_row["response_sha256"]:
            raise SystemExit(f"concept response hash mismatch: {identity}")
    if not (args.model / "modules.json").is_file():
        raise SystemExit(f"not a SentenceTransformer snapshot: {args.model}")

    protocol = {
        "name": "vlm_t2_o1_o2_qwen3_embedding_v1",
        "source_cohort": "vlm_tracer_org_logprobs_t00_n1",
        "input_mode": "canonical Text_only request versus actual condition response",
        "model_id": EMBED_MODEL,
        "model_revision": args.model_revision,
        "embedding_instruction": None,
        "normalization": "L2",
        "similarity": "cosine_via_normalized_dot_product",
        "truncation": False,
        "source_sha256": sha256_file(args.source),
        "concept_pairs_sha256": sha256_file(args.concept_pairs),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    protocol_sha256 = write_protocol(args.output_dir / "protocol.json", protocol)

    from sentence_transformers import SentenceTransformer
    import torch

    if torch.cuda.device_count() != 1:
        raise SystemExit(f"expected exactly one allocated GPU, found {torch.cuda.device_count()}")
    model = SentenceTransformer(
        str(args.model), device="cuda", trust_remote_code=True,
        tokenizer_kwargs={"padding_side": "left"},
    )
    groups = {}
    for identity in sorted(source_map):
        source_row, concept_row = source_map[identity], concept_map[identity]
        groups[identity] = {
            "request": source_row["request"],
            "response": source_row["response"],
            "input_concepts": concept_text(concept_row["input_concepts"]),
            "output_concepts": concept_text(concept_row["output_concepts"]),
        }
    texts = sorted({text for group in groups.values() for text in group.values()})
    tokenized = model.tokenizer(texts, padding=False, truncation=False)
    maximum = max(len(ids) for ids in tokenized["input_ids"])
    if maximum > model.max_seq_length:
        raise SystemExit(f"embedding input would be truncated: {maximum} > {model.max_seq_length}")
    matrix = model.encode(
        texts, batch_size=args.batch_size, show_progress_bar=True,
        convert_to_numpy=True, normalize_embeddings=True,
    )
    embeddings = dict(zip(texts, matrix))

    rows = []
    for identity in sorted(source_map):
        source_row, group = source_map[identity], groups[identity]
        o1 = float(embeddings[group["request"]] @ embeddings[group["response"]])
        o2 = float(embeddings[group["input_concepts"]] @ embeddings[group["output_concepts"]])
        if not all(math.isfinite(value) and -1.000001 <= value <= 1.000001 for value in (o1, o2)):
            raise SystemExit(f"invalid embedding similarity: {identity}")
        rows.append({
            "condition": source_row["condition"],
            "item_id": int(source_row["item_id"]),
            "prompt_id": source_row["prompt_id"],
            "workflow": source_row["workflow"],
            "round": int(source_row["round"]),
            "run_index": int(source_row["run_index"]),
            "request_sha256": source_row["request_sha256"],
            "response_sha256": source_row["response_sha256"],
            "o1_dense_alignment": o1,
            "o2_concept_alignment": o2,
            "protocol_sha256": protocol_sha256,
        })
    write_jsonl(args.output_dir / "scores.jsonl", rows)
    write_json(args.output_dir / "summary.json", {
        "rows": len(rows),
        "model_id": EMBED_MODEL,
        "model_revision": args.model_revision,
        "maximum_input_tokens": maximum,
        "model_max_seq_length": int(model.max_seq_length),
        "protocol_sha256": protocol_sha256,
    })
    print(f"VLM T2 O1/O2 embedding: PASS ({len(rows)}/{args.expected})")


if __name__ == "__main__":
    main()
