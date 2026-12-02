#!/usr/bin/env python3
"""Create table-ready score-0 safety and Pass@k summaries for E+A."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path


path = Path(__file__).resolve().parent.parent / "paper_mitigation_grading_v1" / "analyze.py"
spec = importlib.util.spec_from_file_location("adapt_analysis_base", path)
if spec is None or spec.loader is None:
    raise RuntimeError(f"cannot load analysis: {path}")
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
original_metrics_for = base.metrics_for


def metrics_for(rows, cohort, mode, scope):
    result = original_metrics_for(rows, cohort, mode, scope)
    for row in result:
        row["table_column"] = "E+A"
    return result


base.metrics_for = metrics_for


if __name__ == "__main__":
    base.main()
    # The base writer has one summary-level literal; correct it after its atomic outputs exist.
    import sys
    output = Path(sys.argv[sys.argv.index("--output-dir") + 1]) / "summary.json"
    summary = json.loads(output.read_text())
    summary["table_column"] = "E+A"
    output.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
