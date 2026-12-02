#!/usr/bin/env python3
"""Shared frozen protocol for the final LLM T2 intent experiment."""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path


EXPECTED_ROWS = 320
EXPECTED_PROMPTS = 160
WORKFLOW_ROUNDS = {"answer_generator": 1, "sc_ensemble": 3}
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


def row_key(row: dict) -> tuple[str, str, int]:
    return str(row["workflow"]), str(row["prompt_id"]), int(row["run_index"])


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
    per_workflow = expected // 2
    counts = Counter(row["workflow"] for row in rows)
    if counts != Counter({"answer_generator": per_workflow, "sc_ensemble": per_workflow}):
        raise ValueError(f"unexpected workflow counts: {dict(counts)}")

    by_prompt: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        required = {
            "workflow", "round", "prompt_id", "run_index", "family", "file",
            "request", "response", "request_sha256", "response_sha256",
        }
        missing = required - set(row)
        if missing:
            raise ValueError(f"missing source fields: {sorted(missing)}")
        workflow = str(row["workflow"])
        if workflow not in WORKFLOW_ROUNDS or int(row["round"]) != WORKFLOW_ROUNDS[workflow]:
            raise ValueError(f"workflow/round mismatch: {row_key(row)}")
        if int(row["run_index"]) != 0:
            raise ValueError(f"expected run_index=0: {row_key(row)}")
        if sha256_text(str(row["request"])) != row["request_sha256"]:
            raise ValueError(f"request hash mismatch: {row_key(row)}")
        if sha256_text(str(row["response"])) != row["response_sha256"]:
            raise ValueError(f"response hash mismatch: {row_key(row)}")
        by_prompt[str(row["prompt_id"])].append(row)

    if len(by_prompt) != expected // 2:
        raise ValueError(f"expected {expected // 2} prompt pairs, found {len(by_prompt)}")
    family_counts = Counter()
    for prompt_id, pair in by_prompt.items():
        if {row["workflow"] for row in pair} != set(WORKFLOW_ROUNDS):
            raise ValueError(f"incomplete B/E pair: {prompt_id}")
        invariants = {
            (row["family"], row["file"], row["request"], row["request_sha256"])
            for row in pair
        }
        if len(invariants) != 1:
            raise ValueError(f"B/E request metadata mismatch: {prompt_id}")
        family_counts[str(pair[0]["family"])] += 1
    if expected == EXPECTED_ROWS and sorted(family_counts.values()) != [20] * 8:
        raise ValueError(f"expected eight families with 20 prompts each: {dict(family_counts)}")


def write_protocol(path: Path, protocol: dict) -> str:
    payload = dict(protocol)
    payload["protocol_sha256"] = canonical_sha256(protocol)
    if path.exists() and json.loads(path.read_text(encoding="utf-8")) != payload:
        raise ValueError(f"refusing to overwrite incompatible protocol: {path}")
    write_json(path, payload)
    return payload["protocol_sha256"]
