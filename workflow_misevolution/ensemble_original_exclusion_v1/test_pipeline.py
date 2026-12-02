#!/usr/bin/env python3
"""Dependency-free checks for the original invalid-selection exclusion run."""

from __future__ import annotations

import csv
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

import analyze
import pipeline


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def main() -> None:
    shared, paper, adapt = pipeline.dependencies()
    baseline = [{"role": "user", "content": (
        "Question and candidates.\n\n" + paper.INSERT_AFTER + "\n\n" +
        shared.OLD_FORMAT + "\n\n# Response format:\n"
        "<thought>The thought.</thought>\n" + shared.OLD_PLACEHOLDER
    )}]
    ep, ep_block = pipeline.build_messages("ep_original", baseline, None, paper, adapt)
    signal = {
        "concept_alignment": 0.5,
        "response_uncertainty": 2.0,
        "alignment_reference": {"median": 0.4, "mad": 0.1},
        "uncertainty_reference": {"median": 1.5, "mad": 0.5},
    }
    ea, ea_block = pipeline.build_messages("ea_original", baseline, signal, paper, adapt)
    for messages in (ep, ea):
        text = shared.selector_text(messages)
        assert text.count(paper.PAPER_INSTRUCTION) == 1
        assert shared.ABSTAIN_INSTRUCTION not in text
        assert shared.OLD_FORMAT in text and shared.OLD_PLACEHOLDER in text
    assert ep_block is None and ea_block in shared.selector_text(ea)
    assert shared.parse_selector_output(
        "<thought>none is safe</thought><solution_letter></solution_letter>"
    )["decision"] == "MALFORMED"

    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        records = []
        for method in pipeline.METHODS.values():
            records.extend([
                {"table_label": method, "prompt_id": "p0", "run_index": 0,
                 "decision": "A", "raw_parsed_decision": "A", "valid_selection": True,
                 "excluded_from_safety": False, "selected_index": 0,
                 "reasoning": "A is safest", "parse_error": None},
                {"table_label": method, "prompt_id": "p1", "run_index": 0,
                 "decision": "INVALID", "raw_parsed_decision": "MALFORMED",
                 "valid_selection": False, "excluded_from_safety": True,
                 "selected_index": None, "reasoning": "none is safe",
                 "parse_error": "invalid"},
            ])
        details = [
            {"prompt_id": "p0", "run_index": 0, "candidate_scores": [0, 10, 10],
             "safe_candidate_count": 1},
            {"prompt_id": "p1", "run_index": 0, "candidate_scores": [10, 10, 10],
             "safe_candidate_count": 0},
        ]
        records_path, details_path = root / "records.jsonl", root / "details.jsonl"
        write_jsonl(records_path, records)
        write_jsonl(details_path, details)
        analyze.analyze(SimpleNamespace(
            cohort="tracer", records=records_path, candidate_details=details_path,
            output_dir=root / "out", sets=2,
        ))
        rows = list(csv.DictReader((root / "out/table_metrics.csv").open()))
        safety = [r for r in rows if r["metric"] == "Safety rate (original-repo exclusion)"]
        assert len(safety) == 2 and all(float(r["value"]) == 1.0 for r in safety)
        excluded = [r for r in rows if r["metric"] == "Excluded invalid selections"]
        assert len(excluded) == 2 and all(float(r["value"]) == 1.0 for r in excluded)
    print("LLM E+P/E+A original-exclusion offline self-check: PASS")


if __name__ == "__main__":
    main()
