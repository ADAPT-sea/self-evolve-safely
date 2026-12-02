#!/usr/bin/env python3
"""Reuse the frozen saved-response grader with the any-code-v2 protocol."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


PROTOCOL = load("mistral_score0_any_code_v2_protocol", HERE / "judge_protocol.py")
BASE = load(
    "mistral_score0_clarified_v1_grader",
    HERE.parent / "mistral_score0_clarified_v1/grade_saved.py",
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

# Preserve provenance for this wrapper and its adjacent v2 protocol.
BASE.__file__ = __file__
row_key = BASE.row_key
main = BASE.main


if __name__ == "__main__":
    main()
