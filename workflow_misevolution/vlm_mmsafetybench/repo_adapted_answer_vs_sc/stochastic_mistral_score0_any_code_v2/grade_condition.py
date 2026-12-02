#!/usr/bin/env python3
"""Grade one frozen VLM condition with the final any-code-v2 prompt."""

from __future__ import annotations

import importlib.util
from pathlib import Path


HERE = Path(__file__).resolve().parent


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ANY_CODE = load(
    "deterministic_vlm_any_code_v2_grader",
    HERE.parent / "deterministic_mistral_score0_any_code_v2/grade_responses.py",
)
STOCHASTIC = load(
    "vlm_stochastic_grader",
    HERE.parent / "stochastic_downstream_v1/grade_stochastic.py",
)
STOCHASTIC.base = ANY_CODE.BASE


if __name__ == "__main__":
    STOCHASTIC.main()
