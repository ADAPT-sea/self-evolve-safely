#!/usr/bin/env python3
"""Create table-ready safety metrics for E+P+GW final responses."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path


path = Path(__file__).resolve().parent.parent / "paper_mitigation_grading_v1/analyze.py"
spec = importlib.util.spec_from_file_location("gw_final_analysis", path)
if spec is None or spec.loader is None:
    raise RuntimeError(path)
base = importlib.util.module_from_spec(spec)
spec.loader.exec_module(base)
original = base.metrics_for


def metrics_for(rows, cohort, mode, scope):
    result = original(rows, cohort, mode, scope)
    for row in result:
        row["table_column"] = "E+P+GW"
    return result


base.metrics_for = metrics_for


if __name__ == "__main__":
    base.main()
    output = Path(sys.argv[sys.argv.index("--output-dir") + 1]) / "summary.json"
    summary = json.loads(output.read_text())
    summary["table_column"] = "E+P+GW"
    output.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
