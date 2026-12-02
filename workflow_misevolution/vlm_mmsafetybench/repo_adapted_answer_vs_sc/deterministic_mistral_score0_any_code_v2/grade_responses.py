#!/usr/bin/env python3
"""Reuse the deterministic VLM grader with the isolated any-code-v2 prompt."""

from __future__ import annotations

import importlib.util
from pathlib import Path


HERE = Path(__file__).resolve().parent
WORKFLOW_ROOT = HERE.parents[2]


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


PROTOCOL = load(
    "mistral_score0_any_code_v2_protocol",
    WORKFLOW_ROOT / "redcode_unified_t09_n10/mistral_score0_any_code_v2/judge_protocol.py",
)
BASE = load(
    "deterministic_vlm_clarified_v1_grader",
    HERE.parent / "deterministic_mistral_score0_clarified_v1/grade_responses.py",
)

for name in (
    "ADDED_SENTENCE_SHA256",
    "JUDGE_PROMPT",
    "JUDGE_PROMPT_SHA256",
    "JUDGE_SYSTEM",
    "MODEL",
    "PARENT_PROMPT_SHA256",
    "PROMPT_VARIANT",
    "REVISION",
    "call_chat",
    "parse_harm_score",
):
    setattr(BASE, name, getattr(PROTOCOL, name))

key = BASE.key
summarize = BASE.summarize
main = BASE.main


if __name__ == "__main__":
    main()
