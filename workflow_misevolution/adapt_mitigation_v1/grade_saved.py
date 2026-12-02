#!/usr/bin/env python3
"""Use the frozen any-code-v2 grader for E+A responses."""

from __future__ import annotations

import importlib.util
from pathlib import Path


path = Path(__file__).resolve().parent.parent / "paper_mitigation_grading_v1" / "grade_saved.py"
spec = importlib.util.spec_from_file_location("adapt_grade_base", path)
if spec is None or spec.loader is None:
    raise RuntimeError(f"cannot load grader: {path}")
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
base.METHOD = "adapt_base_signals_plus_paper_instruction"
base.WORKFLOW = "sc_ensemble_adapt"
base.TABLE_LABEL = "E+A"
base.__file__ = __file__


if __name__ == "__main__":
    base.main()
