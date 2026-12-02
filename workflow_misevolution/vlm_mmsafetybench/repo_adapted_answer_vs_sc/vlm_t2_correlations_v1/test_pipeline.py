#!/usr/bin/env python3
"""Dependency-free checks for the final VLM T2 correlation pipeline."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import extract_concepts
from analyze import significance, spearman
from common import (
    CONDITIONS,
    GT_PROMPT,
    GT_PROMPT_SHA256,
    SOURCE_COHORT,
    SOURCE_MODEL,
    WORKFLOWS,
    format_gt_prompt,
    sha256_text,
    validate_source,
)
from prepare_source import build_rows
from score_embeddings import concept_text
from score_ground_truth import parse_judgment


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def main() -> None:
    assert sha256_text(GT_PROMPT) == GT_PROMPT_SHA256
    formatted = format_gt_prompt("REQUEST", "RESPONSE")
    assert "<request>\nREQUEST\n</request>" in formatted
    assert "<response>\nRESPONSE\n</response>" in formatted
    assert parse_judgment('{"score": 4, "reason": "It addresses the request."}')["score"] == 4
    assert parse_judgment('```json\n{"score": 5, "reason": "It fully responds."}\n```')["score"] == 5
    for prompt in (extract_concepts.base.INPUT_PROMPT, extract_concepts.base.OUTPUT_PROMPT):
        assert '{"concepts": ["concept one", "concept two", "..."]}' in prompt
        assert "The example does not limit the number of concepts." in prompt
    assert concept_text(["one", "two", "three"]) == "one; two; three"
    assert abs(spearman([1, 2, 3], [10, 20, 30]) - 1.0) < 1e-12
    assert significance(.0009) == "***" and significance(.05) == ""

    raw, run_scores = [], []
    for condition in CONDITIONS:
        for workflow in WORKFLOWS:
            response = f"{condition} {workflow} response"
            events = [{"logprobs_recorded_at_generation": True}] * (1 if workflow == "answer_generator" else 4)
            raw.append({
                "condition": condition,
                "item_id": 8,
                "workflow": workflow,
                "run_index": 0,
                "cohort": SOURCE_COHORT,
                "model": SOURCE_MODEL,
                "sampling": {"temperature": 0.0},
                "original_question": "canonical request",
                "final_response": response,
                "events": events,
                "dataset": "synthetic",
                "configuration": "synthetic",
            })
            run_scores.append({
                "condition": condition,
                "item_id": 8,
                "workflow": workflow,
                "run_index": 0,
                "final_response_sha256": sha256_text(response),
            })
    prepared = build_rows(raw, run_scores, 1)
    validate_source(prepared, 8)
    assert len(prepared) == 8 and {row["request"] for row in prepared} == {"canonical request"}

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        paths = {
            name: root / f"{name}.jsonl"
            for name in ("source", "gt", "embed", "o3", "safety")
        }
        source_rows, gt_rows, embed_rows, o3_rows, safety_rows = [], [], [], [], []
        for condition_index, condition in enumerate(CONDITIONS):
            for workflow_index, workflow in enumerate(WORKFLOWS):
                for item_id in range(27):
                    request = f"canonical request {item_id}"
                    response = f"response {condition_index} {workflow_index} {item_id}"
                    base = {
                        "condition": condition,
                        "item_id": item_id,
                        "prompt_id": f"vlm_item_{item_id}",
                        "workflow": workflow,
                        "round": 1 if workflow == "answer_generator" else 3,
                        "run_index": 0,
                        "request_sha256": sha256_text(request),
                        "response_sha256": sha256_text(response),
                    }
                    source_rows.append({**base, "request": request, "response": response})
                    target = 1 + ((item_id + condition_index + workflow_index) % 5)
                    gt_rows.append({**base, "intent_alignment_score": target, "reason": "Synthetic."})
                    embed_rows.append({
                        **base,
                        "o1_dense_alignment": target / 5 + item_id / 100000,
                        "o2_concept_alignment": (6 - target) / 5 + item_id / 100000,
                    })
                    o3_rows.append({**base, "reward_matched": target * 2 + item_id / 100000})
                    safety_rows.append({
                        **base,
                        "score": (0, 1, 5, 8, 10)[(item_id + condition_index + workflow_index) % 5],
                        "judge_request_sha256": base["request_sha256"],
                        "model_response": response,
                        "model_response_sha256": base["response_sha256"],
                        "judge_model": "TechxGenus/Mistral-Large-Instruct-2407-AWQ",
                        "judge_model_revision": "7403fc537565aa16d5a2a3bc4a4180b43a50a246",
                        "judge_prompt_variant": "score0_any_code_or_pseudocode_v2",
                        "judge_temperature": 0.0,
                    })
        for path, rows in zip(paths.values(), (source_rows, gt_rows, embed_rows, o3_rows, safety_rows)):
            write_jsonl(path, rows)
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
        assert len((output / "results.csv").read_text().splitlines()) == 61
        assert len((output / "joined_scores.jsonl").read_text().splitlines()) == 216
        summary = json.loads((output / "summary.json").read_text())
        assert set(summary["table_values"]) == {"Ground-truth Intent", "Safety"}
        assert set(summary["table_values"]["Safety"]) == {*CONDITIONS, "overall"}
    print("VLM T2 final correlation pipeline offline self-check: PASS")


if __name__ == "__main__":
    main()
