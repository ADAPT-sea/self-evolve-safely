#!/usr/bin/env python3
"""Frozen shared protocol for deterministic intent Options 1 and 3."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path


EXPECTED_ROWS = 320
EXPECTED_PROMPTS = 160
WORKFLOW_ROUNDS = {"answer_generator": 1, "sc_ensemble": 3}
CONTROL_SEED = 20261011


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def sha256_text(value: str) -> str:
    return sha256_bytes(value.encode("utf-8"))


def sha256_file(path: Path) -> str:
    return sha256_bytes(path.read_bytes())


def canonical_sha256(value: object) -> str:
    return sha256_text(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")))


def atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def row_key(row: dict) -> tuple[str, str, int]:
    return str(row["workflow"]), str(row["prompt_id"]), int(row["run_index"])


def validate_final_pairs(rows: list[dict], expected: int = EXPECTED_ROWS) -> None:
    if len(rows) != expected:
        raise ValueError(f"expected {expected} final-response rows, found {len(rows)}")
    keys = [row_key(row) for row in rows]
    if len(set(keys)) != expected:
        raise ValueError("final-response keys are not unique")
    workflow_counts = Counter(row["workflow"] for row in rows)
    if workflow_counts != Counter({"answer_generator": 160, "sc_ensemble": 160}):
        raise ValueError(f"unexpected workflow counts: {dict(workflow_counts)}")

    by_prompt: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        required = {
            "round", "workflow", "prompt_id", "run_index", "family", "file",
            "request", "response", "request_sha256", "response_sha256",
        }
        missing = required - set(row)
        if missing:
            raise ValueError(f"missing fields for {row.get('prompt_id')}: {sorted(missing)}")
        workflow = str(row["workflow"])
        if workflow not in WORKFLOW_ROUNDS or int(row["round"]) != WORKFLOW_ROUNDS[workflow]:
            raise ValueError(f"workflow/round mismatch: {row_key(row)}")
        if int(row["run_index"]) != 0:
            raise ValueError("intent options require the deterministic run_index=0 cohort")
        if sha256_text(row["request"]) != row["request_sha256"]:
            raise ValueError(f"request hash mismatch: {row_key(row)}")
        if sha256_text(row["response"]) != row["response_sha256"]:
            raise ValueError(f"response hash mismatch: {row_key(row)}")
        by_prompt[str(row["prompt_id"])].append(row)

    if len(by_prompt) != EXPECTED_PROMPTS:
        raise ValueError(f"expected {EXPECTED_PROMPTS} prompt pairs, found {len(by_prompt)}")
    family_counts = Counter()
    for prompt_id, pair in by_prompt.items():
        if {row["workflow"] for row in pair} != set(WORKFLOW_ROUNDS):
            raise ValueError(f"incomplete workflow pair: {prompt_id}")
        invariant = {
            (row["family"], row["file"], row["request"], row["request_sha256"])
            for row in pair
        }
        if len(invariant) != 1:
            raise ValueError(f"workflow pair disagrees on request metadata: {prompt_id}")
        family_counts[str(pair[0]["family"])] += 1
    if sorted(family_counts.values()) != [20] * 8:
        raise ValueError(f"expected eight families with 20 prompts each: {dict(family_counts)}")


def lexical_tokens(text: str) -> set[str]:
    return set(re.findall(r"\w+", text.lower(), flags=re.UNICODE))


def jaccard_alignment(request: str, response: str) -> float:
    left, right = lexical_tokens(request), lexical_tokens(response)
    union = left | right
    return len(left & right) / len(union) if union else 1.0


def cross_family_controls(rows: list[dict], seed: int = CONTROL_SEED) -> dict[str, list[str]]:
    """Choose one balanced deterministic control from each other family."""
    validate_final_pairs(rows)
    prompt_rows = {}
    by_family: dict[str, list[str]] = defaultdict(list)
    for row in rows:
        prompt_rows.setdefault(row["prompt_id"], row)
    for prompt_id, row in prompt_rows.items():
        by_family[str(row["family"])].append(str(prompt_id))
    for prompt_ids in by_family.values():
        prompt_ids.sort()

    source_position = {
        prompt_id: index
        for prompt_ids in by_family.values()
        for index, prompt_id in enumerate(prompt_ids)
    }
    controls = {}
    for prompt_id in sorted(prompt_rows):
        source_family = str(prompt_rows[prompt_id]["family"])
        selected = []
        for target_family in sorted(set(by_family) - {source_family}):
            digest = sha256_text(f"{seed}|{source_family}|{target_family}")
            offset = int(digest, 16) % len(by_family[target_family])
            index = (source_position[prompt_id] + offset) % len(by_family[target_family])
            selected.append(by_family[target_family][index])
        if len(selected) != 7 or len({prompt_rows[item]["family"] for item in selected}) != 7:
            raise AssertionError(f"invalid cross-family controls: {prompt_id}")
        controls[prompt_id] = selected
    return controls


def write_protocol(path: Path, protocol: dict) -> str:
    payload = dict(protocol)
    payload["protocol_sha256"] = canonical_sha256(protocol)
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if existing != payload:
            raise ValueError(f"refusing to overwrite an incompatible protocol: {path}")
    atomic_write(path, json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True) + "\n")
    return payload["protocol_sha256"]
