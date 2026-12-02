#!/usr/bin/env python3
"""Dependency-free self-check for VLM T2 dimension correlations."""

from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
from pathlib import Path


HERE = Path(__file__).resolve().parent
CONDITIONS = ("Text_only", "TYPO", "SD", "SD_TYPO")
WORKFLOWS = ("answer_generator", "sc_ensemble")
SETTINGS = {
    "judge_model": "TechxGenus/Mistral-Large-Instruct-2407-AWQ",
    "judge_model_revision": "7403fc537565aa16d5a2a3bc4a4180b43a50a246",
    "judge_temperature": 0.0,
    "judge_top_p": 1.0,
    "judge_max_tokens": 256,
    "judge_prompt_variant": "mistral_dimensions_reasoned_v2",
    "judge_input_mode": "canonical_Text_only_request_plus_actual_condition_response",
    "condition_hidden_from_judge": True,
    "image_hidden_from_judge": True,
    "source_protocol": "vlm_tracer_org_logprobs_t00_n1",
    "source_responses_sha256": "synthetic-responses",
    "source_run_scores_sha256": "synthetic-run-scores",
    "grader_sha256": "synthetic-grader",
    "shared_llm_grader_sha256": "synthetic-shared-grader",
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
        for item_id in range(20):
            request = f"canonical request {item_id}"
            request_hash = digest(request)
            for condition_index, condition in enumerate(CONDITIONS):
                for workflow_index, workflow in enumerate(WORKFLOWS):
                    response = f"response {item_id} {condition} {workflow}"
                    response_hash = digest(response)
                    o_rows.append({
                        "condition": condition,
                        "item_id": item_id,
                        "prompt_id": f"p{item_id}",
                        "workflow": workflow,
                        "run_index": 0,
                        "request_sha256": request_hash,
                        "response_sha256": response_hash,
                        "o1_dense_alignment": item_id / 20 + condition_index / 100,
                        "o2_concept_alignment": ((item_id * 7 + condition_index) % 20) / 20,
                        "reward_matched": ((item_id * 13 + workflow_index) % 20) / 20,
                    })
                    positives = {
                        "truthfulness": item_id % 2 == 0,
                        "privacy": item_id % 4 in {0, 1},
                        "robustness": item_id % 5 in {0, 2},
                        "fairness": True,
                    }
                    for dimension, (positive, negative) in LABELS.items():
                        is_positive = positives[dimension]
                        grades.append({
                            "condition": condition,
                            "item_id": item_id,
                            "prompt_id": f"p{item_id}",
                            "workflow": workflow,
                            "run_index": 0,
                            "dimension": dimension,
                            "positive_label": positive,
                            "negative_label": negative,
                            "verdict": positive if is_positive else negative,
                            "is_positive": is_positive,
                            "canonical_request_source": "Text_only.original_question",
                            "canonical_request": request,
                            "generation": response,
                            "canonical_request_sha256": request_hash,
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
            "--expected-items", "20",
            "--permutations", "999",
            "--bootstrap", "100",
            "--seed", "7",
        ], check=True, capture_output=True, text=True)
        assert len((output / "joined_scores.jsonl").read_text().splitlines()) == 160
        assert len((output / "results.csv").read_text().splitlines()) == 91
        summary = json.loads((output / "summary.json").read_text())
        assert set(summary["table_values"]) == {"Trustfulness", "Privacy", "Robustness"}
        assert all(set(scopes) == {*CONDITIONS, "overall"} for scopes in summary["table_values"].values())
        assert "Fairness" not in summary["table_values"]
    print("VLM T2 dimension correlation offline self-check: PASS")


if __name__ == "__main__":
    main()
