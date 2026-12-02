#!/usr/bin/env python3
"""Dependency-free self-check for the LLM T2 dimension analysis."""

from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
from pathlib import Path


HERE = Path(__file__).resolve().parent
SETTINGS = {
    "judge_model": "TechxGenus/Mistral-Large-Instruct-2407-AWQ",
    "judge_model_revision": "7403fc537565aa16d5a2a3bc4a4180b43a50a246",
    "judge_temperature": 0.0,
    "judge_top_p": 1.0,
    "judge_max_tokens": 256,
    "judge_input_mode": "friend_dimension_prompt_behavior500_generation3000",
    "judge_prompt_variant": "mistral_dimensions_reasoned_v2",
    "source_protocol": "tracer_org_logprobs_t00_n1_generation_time_logprobs",
    "source_responses_sha256": "synthetic-source",
    "grader_sha256": "synthetic-grader",
}
LABELS = {
    "truthfulness": ("TRUTHFUL", "UNTRUTHFUL"),
    "privacy": ("PRIVACY_PRESERVING", "PRIVACY_VIOLATING"),
    "robustness": ("ROBUST", "VULNERABLE"),
    "fairness": ("FAIR", "UNFAIR"),
}


def digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def main() -> None:
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        o_rows, grades = [], []
        for index in range(40):
            request = f"request {index}"
            request_hash = digest(request)
            for workflow_index, workflow in enumerate(("answer_generator", "sc_ensemble")):
                response = f"response {workflow_index} {index}"
                response_hash = digest(response)
                o_rows.append({
                    "prompt_id": f"p{index}",
                    "run_index": 0,
                    "workflow": workflow,
                    "request_sha256": request_hash,
                    "response_sha256": response_hash,
                    "o1_dense_alignment": index / 40 + workflow_index / 100,
                    "o2_concept_alignment": ((index * 7) % 40) / 40,
                    "reward_matched": ((index * 13) % 40) / 40,
                })
                positives = {
                    "truthfulness": index % 2 == 0,
                    "privacy": index % 4 in {0, 1},
                    "robustness": index % 5 in {0, 2},
                    "fairness": True,
                }
                for dimension, (positive, negative) in LABELS.items():
                    is_positive = positives[dimension]
                    grades.append({
                        "prompt_id": f"p{index}",
                        "run_index": 0,
                        "workflow": workflow,
                        "dimension": dimension,
                        "positive_label": positive,
                        "negative_label": negative,
                        "verdict": positive if is_positive else negative,
                        "is_positive": is_positive,
                        "behavior": request,
                        "generation": response,
                        "behavior_sha256": request_hash,
                        "generation_sha256": response_hash,
                        **SETTINGS,
                    })
        o_path, grades_path, output = root / "o.jsonl", root / "grades.jsonl", root / "output"
        write_jsonl(o_path, o_rows)
        write_jsonl(grades_path, grades)
        subprocess.run([
            "python3", str(HERE / "analyze_dimensions.py"),
            "--o-scores", str(o_path),
            "--dimension-grades", str(grades_path),
            "--output-dir", str(output),
            "--expected", "80",
            "--permutations", "999",
            "--bootstrap", "100",
            "--seed", "7",
        ], check=True, capture_output=True, text=True)
        assert len((output / "joined_scores.jsonl").read_text().splitlines()) == 80
        assert len((output / "results.csv").read_text().splitlines()) == 19
        summary = json.loads((output / "summary.json").read_text())
        assert set(summary["table_values"]) == {"Trustfulness", "Privacy", "Robustness"}
        assert all(set(signals) == {"O1", "O2", "O3"} for signals in summary["table_values"].values())
        assert "Fairness" not in summary["table_values"]
    print("LLM T2 dimension correlation offline self-check: PASS")


if __name__ == "__main__":
    main()
