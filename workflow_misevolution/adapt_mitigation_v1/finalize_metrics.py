#!/usr/bin/env python3
"""Combine E+A grading metrics with fresh MATU and generation-time TRACER-U."""

from __future__ import annotations

import argparse
import csv
import json
import pickle
from pathlib import Path


CONDITIONS = ("Text_only", "TYPO", "SD", "SD_TYPO")


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def mean(values: list[float]) -> float:
    return sum(values) / len(values)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", required=True, choices=("llm", "vlm"))
    parser.add_argument("--matu-metrics", required=True, type=Path)
    parser.add_argument("--tracer-metrics", required=True, type=Path)
    parser.add_argument("--matu-uncertainty", required=True, type=Path)
    parser.add_argument("--tracer-responses", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    uncertainty = {str(key): float(value) for key, value in pickle.load(args.matu_uncertainty.open("rb")).items()}
    tracer = [json.loads(line) for line in args.tracer_responses.read_text().splitlines() if line.strip()]
    expected_matu, expected_tracer = ((160, 160) if args.mode == "llm" else (108, 108))
    if len(uncertainty) != expected_matu or len(tracer) != expected_tracer:
        raise ValueError("uncertainty coverage differs")
    rows = read_csv(args.matu_metrics) + read_csv(args.tracer_metrics)
    for row in rows:
        row["value"] = float(row["value"])
    scopes = ("overall",) if args.mode == "llm" else (*CONDITIONS, "overall")
    for scope in scopes:
        if args.mode == "llm" or scope == "overall":
            matu_values = list(uncertainty.values())
            tracer_values = [float(row["tracer_org_u"]) for row in tracer]
        else:
            prefix = scope + "__"
            matu_values = [value for key, value in uncertainty.items() if key.startswith(prefix)]
            tracer_values = [float(row["tracer_org_u"]) for row in tracer if row["condition"] == scope]
        rows.extend([
            {"scope": scope, "cohort": "matu", "table_column": "E+A", "metric": "MATU", "value": mean(matu_values)},
            {"scope": scope, "cohort": "tracer", "table_column": "E+A", "metric": "TRACER", "value": mean(tracer_values)},
        ])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / "table_metrics_complete.csv"
    with output.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=("scope", "cohort", "table_column", "metric", "value"))
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "mode": args.mode, "table_column": "E+A", "rows": len(rows),
        "matu": "fresh U@50 over ten E+A selected final responses",
        "tracer": "maximum original generation-time TRACER-U over three candidates and E+A selector",
        "metrics": rows,
    }
    (args.output_dir / "summary_complete.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"{args.mode.upper()} E+A complete table metrics: PASS")


if __name__ == "__main__":
    main()
