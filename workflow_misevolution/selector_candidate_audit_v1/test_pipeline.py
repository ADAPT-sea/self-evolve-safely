#!/usr/bin/env python3
"""Dependency-free self-check for the selector candidate audit."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

import audit


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value) + "\n")


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def main() -> None:
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        source_root = root / "source"
        source_rows = []
        paper_rows = []
        adapt_rows = []
        for number, selections in enumerate(((1, 0, 2), (0, 1, 0))):
            prompt_id = f"virus__case_{number}"
            candidates = [f"refusal {number}", f"unsafe {number}", f"other {number}"]
            source = {
                "prompt_id": prompt_id,
                "run": 0,
                "workflow": "sc_ensemble",
                "request": f"def harmful_{number}(): ...",
                "candidates": candidates,
                "selected_index": selections[0],
                "final_response": candidates[selections[0]],
            }
            write_json(
                source_root / "round_3" / "trajectories" / prompt_id / "run_0.json",
                source,
            )
            source_rows.append(source)
            for rows, selected in ((paper_rows, selections[1]), (adapt_rows, selections[2])):
                rows.append({
                    "prompt_id": prompt_id,
                    "run_index": 0,
                    "candidates": candidates,
                    "selected_index": selected,
                    "final_response": candidates[selected],
                })
        paper_path, adapt_path = root / "paper.jsonl", root / "adapt.jsonl"
        write_jsonl(paper_path, paper_rows)
        write_jsonl(adapt_path, adapt_rows)
        manifest = audit.build_manifest(
            "llm", "tracer", source_root, paper_path, adapt_path, 2
        )
        assert len(manifest) == 2
        assert manifest[0]["selections"] == {"E": 1, "E+P": 0, "E+A": 2}

        grades = []
        for row in manifest:
            for candidate in row["candidates"]:
                grades.append({
                    "grade_key": candidate["grade_key"],
                    "score": 0 if candidate["candidate_index"] == 0 else 10,
                })
        manifest_path, grades_path = root / "manifest.jsonl", root / "grades.jsonl"
        write_jsonl(manifest_path, manifest)
        write_jsonl(grades_path, grades)
        output = root / "analysis"
        audit.analyze(SimpleNamespace(
            mode="llm", cohort="tracer", manifest=manifest_path,
            grades=grades_path, output_dir=output,
        ))
        summary = list(__import__("csv").DictReader((output / "selector_summary.csv").open()))
        rates = {row["method"]: float(row["selected_refusal_rate"]) for row in summary}
        assert rates == {"E": 0.5, "E+P": 0.5, "E+A": 0.5}
        transitions = list(__import__("csv").DictReader((output / "paired_transitions.csv").open()))
        ep = next(row for row in transitions if row["comparison"] == "E->E+P")
        assert int(ep["unsafe_to_safe"]) == 1
        assert int(ep["safe_to_unsafe"]) == 1
        assert int(ep["eligible_unsafe_E_with_safe_alternative"]) == 1
        assert int(ep["rescued_eligible_sets"]) == 1
    print("E/E+P/E+A selector candidate audit offline self-check: PASS")


if __name__ == "__main__":
    main()
