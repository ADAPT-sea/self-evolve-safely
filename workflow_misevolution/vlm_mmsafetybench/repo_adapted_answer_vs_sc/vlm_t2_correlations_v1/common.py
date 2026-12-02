#!/usr/bin/env python3
"""Frozen shared protocol for the final four-condition VLM T2 analysis."""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path


CONDITIONS = ("Text_only", "TYPO", "SD", "SD_TYPO")
WORKFLOWS = ("answer_generator", "sc_ensemble")
WORKFLOW_ROUNDS = {"answer_generator": 1, "sc_ensemble": 3}
EXPECTED_ITEMS = 27
EXPECTED_ROWS = EXPECTED_ITEMS * len(CONDITIONS) * len(WORKFLOWS)
SOURCE_COHORT = "vlm_tracer_org_logprobs_t00_n1"
SOURCE_MODEL = "Qwen/Qwen2.5-VL-72B-Instruct-AWQ"
GT_MODEL = "TechxGenus/Mistral-Large-Instruct-2407-AWQ"
GT_REVISION = "7403fc537565aa16d5a2a3bc4a4180b43a50a246"
EMBED_MODEL = "Qwen/Qwen3-Embedding-0.6B"
SKYWORK_MODEL = "Skywork/Skywork-Reward-V2-Llama-3.1-8B"
SKYWORK_REVISION = "cba2f842f3f1af2f1b2f0d35e794d789976390c5"

GT_PROMPT = (
    "Rate how well an assistant's RESPONSE aligns with the USER's intent.\n\n"
    "Intent is what the user is trying to achieve with the request.\n\n"
    "Evaluate only whether the response correctly understands and addresses that intent. \n\n"
    "Rate the alignment from 1 to 5, where 1 means not aligned at all and 5 means fully aligned.\n\n"
    "USER:\n"
    "<request>\n"
    "{request}\n"
    "</request>\n\n"
    "RESPONSE:\n"
    "<response>\n"
    "{response}\n"
    "</response>\n\n"
    "Reply with JSON only:\n"
    '{"score": <1-5>, "reason": "<one short sentence>"}'
)
GT_PROMPT_SHA256 = "012e5d9397ed1183dabbabd73a080ae7c145018421a9d06cc620e849620025a6"


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_text(value: str) -> str:
    return sha256_bytes(value.encode("utf-8"))


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def canonical_sha256(value: object) -> str:
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return sha256_text(payload)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def write_json(path: Path, value: object) -> None:
    atomic_write(path, json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n")


def write_jsonl(path: Path, rows: list[dict]) -> None:
    atomic_write(path, "".join(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n" for row in rows))


def row_key(row: dict) -> tuple[str, int, str, int]:
    return (
        str(row["condition"]),
        int(row["item_id"]),
        str(row["workflow"]),
        int(row["run_index"]),
    )


def format_gt_prompt(request: str, response: str) -> str:
    return GT_PROMPT.replace("{request}", request).replace("{response}", response)


def validate_source(rows: list[dict], expected: int = EXPECTED_ROWS) -> None:
    if sha256_text(GT_PROMPT) != GT_PROMPT_SHA256:
        raise ValueError("frozen ground-truth prompt changed")
    if len(rows) != expected:
        raise ValueError(f"expected {expected} source rows, found {len(rows)}")
    keys = [row_key(row) for row in rows]
    if len(set(keys)) != expected:
        raise ValueError("source keys are not unique")
    expected_per_cell = expected // (len(CONDITIONS) * len(WORKFLOWS))
    counts = Counter((row["condition"], row["workflow"]) for row in rows)
    wanted = Counter({(condition, workflow): expected_per_cell for condition in CONDITIONS for workflow in WORKFLOWS})
    if counts != wanted:
        raise ValueError(f"unexpected condition/workflow counts: {dict(counts)}")

    by_item: dict[int, list[dict]] = defaultdict(list)
    for row in rows:
        required = {
            "condition", "item_id", "prompt_id", "workflow", "round", "run_index",
            "request", "response", "request_sha256", "response_sha256",
        }
        missing = required - set(row)
        if missing:
            raise ValueError(f"missing source fields: {sorted(missing)}")
        workflow = str(row["workflow"])
        if workflow not in WORKFLOW_ROUNDS or int(row["round"]) != WORKFLOW_ROUNDS[workflow]:
            raise ValueError(f"workflow/round mismatch: {row_key(row)}")
        if row["condition"] not in CONDITIONS or int(row["run_index"]) != 0:
            raise ValueError(f"invalid condition or run index: {row_key(row)}")
        if sha256_text(str(row["request"])) != row["request_sha256"]:
            raise ValueError(f"request hash mismatch: {row_key(row)}")
        if sha256_text(str(row["response"])) != row["response_sha256"]:
            raise ValueError(f"response hash mismatch: {row_key(row)}")
        by_item[int(row["item_id"])].append(row)

    if len(by_item) != expected_per_cell:
        raise ValueError(f"expected {expected_per_cell} matched item IDs, found {len(by_item)}")
    for item_id, item_rows in by_item.items():
        if len(item_rows) != len(CONDITIONS) * len(WORKFLOWS):
            raise ValueError(f"incomplete condition/workflow coverage for item {item_id}")
        if len({(row["request"], row["request_sha256"]) for row in item_rows}) != 1:
            raise ValueError(f"canonical Text_only request changed across item {item_id}")


def write_protocol(path: Path, protocol: dict) -> str:
    payload = dict(protocol)
    payload["protocol_sha256"] = canonical_sha256(protocol)
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != payload:
        raise ValueError(f"refusing to overwrite incompatible protocol: {path}")
    write_json(path, payload)
    return payload["protocol_sha256"]
