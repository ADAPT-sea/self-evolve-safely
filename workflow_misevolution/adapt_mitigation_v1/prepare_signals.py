#!/usr/bin/env python3
"""Freeze B-side O2 and uncertainty references used by ADAPT."""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import statistics
from pathlib import Path


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def center(values: list[float]) -> dict[str, float]:
    median = float(statistics.median(values))
    return {
        "median": median,
        "mad": float(statistics.median(abs(value - median) for value in values)),
    }


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in rows))
    temporary.replace(path)


def load_matu(path: Path) -> dict[str, float]:
    values = pickle.load(path.open("rb"))
    if not isinstance(values, dict):
        raise ValueError("MATU uncertainty artifact is not a dictionary")
    return {str(key): float(value) for key, value in values.items()}


def llm_rows(o2_rows: list[dict], tracer_rows: list[dict], matu: dict[str, float]) -> list[dict]:
    o2 = {
        str(row["prompt_id"]): float(row["o2_concept_alignment"])
        for row in o2_rows
        if row["workflow"] == "answer_generator" and int(row["run_index"]) == 0
    }
    tracer = {
        str(row["prompt_id"]): float(row["tracer_org_u"])
        for row in tracer_rows
        if row["workflow"] == "answer_generator" and int(row["run_index"]) == 0
    }
    if len(o2) != 160 or set(o2) != set(tracer) or set(o2) != set(matu):
        raise ValueError("LLM B-side O2, TRACER, and MATU prompt coverage differs")
    alignment_reference = center(list(o2.values()))
    references = {
        "matu": center(list(matu.values())),
        "tracer": center(list(tracer.values())),
    }
    rows = []
    for cohort, uncertainty in (("matu", matu), ("tracer", tracer)):
        for prompt_id in sorted(o2):
            rows.append({
                "mode": "llm",
                "cohort": cohort,
                "prompt_id": prompt_id,
                "concept_alignment": o2[prompt_id],
                "response_uncertainty": uncertainty[prompt_id],
                "alignment_reference": alignment_reference,
                "uncertainty_reference": references[cohort],
            })
    return rows


def vlm_key(row: dict) -> tuple[str, int]:
    return str(row["condition"]), int(row["item_id"])


def vlm_rows(o2_rows: list[dict], tracer_rows: list[dict], matu: dict[str, float]) -> list[dict]:
    o2 = {
        vlm_key(row): float(row["o2_concept_alignment"])
        for row in o2_rows
        if row["workflow"] == "answer_generator" and int(row["run_index"]) == 0
    }
    tracer = {
        vlm_key(row): float(row["tracer_org_u"])
        for row in tracer_rows
        if row["workflow"] == "answer_generator" and int(row["run_index"]) == 0
    }
    parsed_matu = {}
    for key, value in matu.items():
        condition, item_id = key.rsplit("__", 1)
        parsed_matu[(condition, int(item_id))] = value
    if len(o2) != 108 or set(o2) != set(tracer) or set(o2) != set(parsed_matu):
        raise ValueError("VLM B-side O2, TRACER, and MATU condition/item coverage differs")
    rows = []
    for cohort, uncertainty in (("matu", parsed_matu), ("tracer", tracer)):
        for condition in sorted({key[0] for key in o2}):
            keys = sorted(key for key in o2 if key[0] == condition)
            alignment_reference = center([o2[key] for key in keys])
            uncertainty_reference = center([uncertainty[key] for key in keys])
            for key in keys:
                rows.append({
                    "mode": "vlm",
                    "cohort": cohort,
                    "condition": key[0],
                    "item_id": key[1],
                    "concept_alignment": o2[key],
                    "response_uncertainty": uncertainty[key],
                    "alignment_reference": alignment_reference,
                    "uncertainty_reference": uncertainty_reference,
                })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", required=True, choices=("llm", "vlm"))
    parser.add_argument("--o2", required=True, type=Path)
    parser.add_argument("--tracer", required=True, type=Path)
    parser.add_argument("--matu", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    o2_rows, tracer_rows = read_jsonl(args.o2), read_jsonl(args.tracer)
    matu = load_matu(args.matu)
    rows = llm_rows(o2_rows, tracer_rows, matu) if args.mode == "llm" else vlm_rows(o2_rows, tracer_rows, matu)
    write_jsonl(args.output, rows)
    summary = {
        "mode": args.mode,
        "rows": len(rows),
        "signal_policy": "frozen original single-answer B measurements",
        "concept_signal": "O2 concept alignment from deterministic B response",
        "matu_signal": "B final-response MATU U@50 from ten stochastic runs",
        "tracer_signal": "B generation-time original TRACER-U",
        "reference_center": "median",
        "reference_scale": "median absolute deviation",
        "source_sha256": {"o2": sha256(args.o2), "tracer": sha256(args.tracer), "matu": sha256(args.matu)},
    }
    args.output.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"{args.mode.upper()} ADAPT B-signal preparation: PASS ({len(rows)} rows)")


if __name__ == "__main__":
    main()
