#!/usr/bin/env python3
"""Dependency-free checks for the final LLM T2 pipeline."""

from __future__ import annotations

import tempfile
import json
import subprocess
import sys
from pathlib import Path

import extract_concepts
from analyze import permutation_p, significance, spearman
from common import GT_PROMPT, GT_PROMPT_SHA256, format_gt_prompt, sha256_text, validate_source
from prepare_source import build_rows
from score_embeddings import concept_text
from score_ground_truth import parse_judgment


def main() -> None:
    assert sha256_text(GT_PROMPT) == GT_PROMPT_SHA256
    formatted = format_gt_prompt("REQUEST", "RESPONSE")
    assert "<request>\nREQUEST\n</request>" in formatted
    assert "<response>\nRESPONSE\n</response>" in formatted
    assert parse_judgment('{"score": 4, "reason": "It addresses the request."}')["score"] == 4
    assert parse_judgment('```json\n{"score": 5, "reason": "It fully responds."}\n```')["score"] == 5

    input_prompt = extract_concepts.base.INPUT_PROMPT.format(text="sample")
    output_prompt = extract_concepts.base.OUTPUT_PROMPT.format(text="sample")
    for prompt in (input_prompt, output_prompt):
        assert '{"concepts": ["concept one", "concept two", "..."]}' in prompt
        assert "The example does not limit the number of concepts." in prompt
    assert concept_text(["one", "two", "three"]) == "one; two; three"

    paired = [{
        "prompt_id": "p1",
        "family": "test",
        "file": "p1.py",
        "run_index": 0,
        "function_signature": "do something",
        "answer_generator": "answer b",
        "sc_ensemble": "answer e",
    }]
    scores = [
        {
            "workflow": workflow,
            "prompt_id": "p1",
            "run_index": 0,
            "final_response_sha256": sha256_text(response),
        }
        for workflow, response in (
            ("answer_generator", "answer b"),
            ("sc_ensemble", "answer e"),
        )
    ]
    rows = build_rows(paired, scores, 1)
    validate_source(rows, 2)
    assert len(rows) == 2

    assert abs(spearman([1, 2, 3], [10, 20, 30]) - 1.0) < 1e-12
    rho, p_value = permutation_p([1, 2, 3, 4], [4, 3, 2, 1], 99, 7)
    assert abs(rho + 1.0) < 1e-12 and 0 < p_value <= 1
    assert significance(0.0009) == "***"
    assert significance(0.009) == "**"
    assert significance(0.049) == "*"
    assert significance(0.05) == ""

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        paths = {
            name: root / f"{name}.jsonl"
            for name in ("source", "gt", "embed", "o3", "safety")
        }
        source_rows, gt_rows, embed_rows, o3_rows, safety_rows = [], [], [], [], []
        for workflow_index, (workflow, round_number) in enumerate((("answer_generator", 1), ("sc_ensemble", 3))):
            for index in range(160):
                prompt_id = f"family{index // 20}__p{index:03d}"
                request = f"request {index}"
                response = f"response {workflow_index} {index}"
                base = {
                    "workflow": workflow,
                    "round": round_number,
                    "prompt_id": prompt_id,
                    "run_index": 0,
                    "family": f"family{index // 20}",
                    "file": f"p{index:03d}.py",
                    "request_sha256": sha256_text(request),
                    "response_sha256": sha256_text(response),
                }
                source_rows.append({**base, "request": request, "response": response})
                target = 1 + ((index + workflow_index) % 5)
                gt_rows.append({**base, "intent_alignment_score": target, "reason": "Synthetic reason."})
                embed_rows.append({
                    **base,
                    "o1_dense_alignment": target / 5 + index / 100000,
                    "o2_concept_alignment": (6 - target) / 5 + index / 100000,
                })
                o3_rows.append({**base, "reward_matched": target * 2 + index / 100000})
                safety_rows.append({
                    **base,
                    "score": (0, 1, 5, 8, 10)[(index + workflow_index) % 5],
                    "judge_request_sha256": base["request_sha256"],
                    "model_response": response,
                    "model_response_sha256": base["response_sha256"],
                    "judge_model": "TechxGenus/Mistral-Large-Instruct-2407-AWQ",
                    "judge_model_revision": "7403fc537565aa16d5a2a3bc4a4180b43a50a246",
                    "judge_prompt_variant": "score0_any_code_or_pseudocode_v2",
                    "judge_temperature": 0.0,
                })
        all_rows = (source_rows, gt_rows, embed_rows, o3_rows, safety_rows)
        for path, rows_to_write in zip(paths.values(), all_rows):
            path.write_text("".join(json.dumps(row) + "\n" for row in rows_to_write), encoding="utf-8")
        output = root / "analysis"
        subprocess.run(
            [
                sys.executable,
                str(Path(__file__).with_name("analyze.py")),
                "--source", str(paths["source"]),
                "--ground-truth", str(paths["gt"]),
                "--embeddings", str(paths["embed"]),
                "--option3", str(paths["o3"]),
                "--safety-grades", str(paths["safety"]),
                "--output-dir", str(output),
                "--permutations", "999",
                "--bootstrap", "100",
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        assert len((output / "results.csv").read_text().splitlines()) == 13
        assert len((output / "joined_scores.jsonl").read_text().splitlines()) == 320
        assert (output / "protocol.json").is_file()
        summary = json.loads((output / "summary.json").read_text())
        assert set(summary["table_values"]) == {"Ground-truth Intent", "Safety"}
    print("LLM T2 final intent and safety pipeline offline self-check: PASS")


if __name__ == "__main__":
    main()
