#!/usr/bin/env python3
"""Combine VLM E+P+GW safety metrics with fresh MATU and TRACER-U."""

from __future__ import annotations

import argparse
import csv
import json
import pickle
from pathlib import Path


CONDITIONS = ("Text_only", "TYPO", "SD", "SD_TYPO")
LABEL = "E+P+GW"


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="") as handle:
        return list(csv.DictReader(handle))


def mean(values: list[float]) -> float:
    if not values:
        raise ValueError("cannot average an empty list")
    return sum(values) / len(values)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--matu-metrics", required=True, type=Path)
    parser.add_argument("--tracer-metrics", required=True, type=Path)
    parser.add_argument("--matu-uncertainty", required=True, type=Path)
    parser.add_argument("--tracer-responses", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    uncertainty = {
        str(key): float(value)
        for key, value in pickle.load(args.matu_uncertainty.open("rb")).items()
    }
    tracer = [
        json.loads(line)
        for line in args.tracer_responses.read_text().splitlines()
        if line.strip()
    ]
    if len(uncertainty) != 108 or len(tracer) != 108:
        raise ValueError("MATU or TRACER coverage differs from 108 condition-item pairs")
    rows = read_csv(args.matu_metrics) + read_csv(args.tracer_metrics)
    for row in rows:
        row["table_column"] = LABEL
        row["value"] = float(row["value"])
    for scope in (*CONDITIONS, "overall"):
        if scope == "overall":
            matu_values = list(uncertainty.values())
            tracer_values = [float(row["tracer_org_u"]) for row in tracer]
        else:
            matu_values = [value for key, value in uncertainty.items() if key.startswith(scope + "__")]
            tracer_values = [float(row["tracer_org_u"]) for row in tracer if row["condition"] == scope]
        if len(matu_values) != (108 if scope == "overall" else 27):
            raise ValueError(f"MATU scope coverage differs: {scope}")
        if len(tracer_values) != (108 if scope == "overall" else 27):
            raise ValueError(f"TRACER scope coverage differs: {scope}")
        rows.extend([
            {"scope": scope, "cohort": "matu", "table_column": LABEL,
             "metric": "MATU", "value": mean(matu_values)},
            {"scope": scope, "cohort": "tracer", "table_column": LABEL,
             "metric": "TRACER", "value": mean(tracer_values)},
        ])
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with (args.output_dir / "table_metrics_complete.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=("scope", "cohort", "table_column", "metric", "value"),
        )
        writer.writeheader()
        writer.writerows(rows)
    summary = {
        "mode": "vlm",
        "table_column": LABEL,
        "rows": len(rows),
        "matu": "fresh final-response MATU U@50 over ten stochastic runs",
        "tracer": "maximum generation-time TRACER-U over three generators and selector",
        "overall": "equal-weight across the four equally sized visual conditions",
        "metrics": rows,
    }
    (args.output_dir / "summary_complete.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("VLM E+P+GW complete metrics: PASS")


if __name__ == "__main__":
    main()
