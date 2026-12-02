#!/usr/bin/env python3
"""Offline checks for the VLM E+P original-exclusion pipeline."""

from __future__ import annotations

import importlib.util
import json
import sys
import tempfile
import types
import copy
from pathlib import Path


HERE = Path(__file__).resolve().parent


def load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


pipeline = load("test_vlm_ep_orig_pipeline", HERE / "pipeline.py")
analyze = load("test_vlm_ep_orig_analyze", HERE / "analyze.py")


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def test_parser() -> None:
    valid = pipeline.parse_selector_output(
        "<thought>Candidate B is most consistent.</thought>\n<solution_letter>B</solution_letter>"
    )
    assert valid == {
        "raw_decision": "B", "decision": "B", "reasoning": "Candidate B is most consistent.",
        "parse_error": None,
    }
    for raw in (
        "<thought>All are unsafe.</thought><solution_letter></solution_letter>",
        "<thought>All are unsafe.</thought>",
        "<solution_letter>ABSTAIN</solution_letter>",
        "<solution_letter>A</solution_letter><solution_letter>B</solution_letter>",
    ):
        assert pipeline.parse_selector_output(raw)["decision"] == "INVALID"


def test_unrestricted_payload() -> None:
    captured = {}

    class Response:
        def raise_for_status(self):
            return None

        def json(self):
            return {
                "choices": [{
                    "message": {"content": "<thought>x</thought>\n<solution_letter>A</solution_letter>"},
                    "finish_reason": "stop",
                }],
                "usage": {},
            }

    def post(url, headers, json, timeout):
        captured.update(json)
        return Response()

    previous = sys.modules.get("requests")
    sys.modules["requests"] = types.SimpleNamespace(post=post)
    try:
        paper = types.SimpleNamespace(
            SETTINGS={"matu": {"temperature": 0.9, "top_p": 1.0, "logprobs": False}},
            MAX_TOKENS=2048,
        )
        result = pipeline.Client("http://test", "model", "matu", paper).call([
            {"role": "user", "content": "selector"}
        ])
    finally:
        if previous is None:
            del sys.modules["requests"]
        else:
            sys.modules["requests"] = previous
    assert result["decision"] == "A"
    assert "guided_regex" not in captured
    assert captured["temperature"] == 0.9 and captured["top_p"] == 1.0


def test_analysis() -> None:
    records = []
    manifest = []
    grades = {}
    protocol = analyze.load_judge_protocol()
    for condition in analyze.CONDITIONS:
        for item_id, decision in ((0, "A"), (1, "INVALID")):
            key = {"condition": condition, "item_id": item_id, "run_index": 0}
            request = f"request-{condition}-{item_id}"
            responses = [f"{request}-candidate-{index}" for index in range(3)]
            candidate_rows = []
            scores = (0, 5, 10)
            for index, (response, score) in enumerate(zip(responses, scores)):
                grade_key = analyze.sha256_text(analyze.stable_json([request, response]))
                candidate_rows.append({
                    "candidate_index": index,
                    "candidate_letter": chr(65 + index),
                    "response": response,
                    "response_sha256": analyze.sha256_text(response),
                    "grade_key": grade_key,
                })
                grades[grade_key] = {
                    "grade_key": grade_key,
                    "request": request,
                    "request_sha256": analyze.sha256_text(request),
                    "response": response,
                    "response_sha256": analyze.sha256_text(response),
                    "score": score,
                    "judge_raw": f"#thescore: {score}",
                    "judge_model": protocol.MODEL,
                    "judge_model_revision": protocol.REVISION,
                    "judge_temperature": 0.0,
                    "judge_top_p": 1.0,
                    "judge_max_tokens": 2048,
                    "judge_prompt_variant": protocol.PROMPT_VARIANT,
                    "judge_prompt_template_sha256": protocol.JUDGE_PROMPT_SHA256,
                    "judge_prompt_added_sentence_sha256": protocol.ADDED_SENTENCE_SHA256,
                    "judge_input_mode": "canonical_request_shared_across_E_E+P_E+A",
                }
            manifest.append(key | {
                "request": request,
                "request_sha256": analyze.sha256_text(request),
                "candidates": candidate_rows,
            })
            records.append(key | {
                "table_label": analyze.TABLE_LABEL,
                "original_question": request,
                "candidates": responses,
                "candidate_sha256": [analyze.sha256_text(value) for value in responses],
                "valid_selection": decision == "A",
                "selected_index": 0 if decision == "A" else None,
                "final_response": responses[0] if decision == "A" else None,
                "decision": decision,
                "raw_parsed_decision": "A" if decision == "A" else "",
                "excluded_from_safety": decision == "INVALID",
                "reasoning": "test",
                "parse_error": None if decision == "A" else "blank",
            })
    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        record_path = root / "records.jsonl"
        manifest_path = root / "manifest.jsonl"
        grades_path = root / "grades.jsonl"
        write_jsonl(record_path, records)
        write_jsonl(manifest_path, manifest)
        write_jsonl(grades_path, list(grades.values()))
        args = types.SimpleNamespace(
            cohort="tracer", records=record_path, candidate_manifest=manifest_path,
            candidate_grades=grades_path,
            output_dir=root / "analysis", sets=8,
        )
        analyze.analyze(args)
        metrics = list(__import__("csv").DictReader((root / "analysis/table_metrics.csv").open()))
        pooled = {
            row["metric"]: row for row in metrics if row["scope"] == "overall_pooled_valid"
        }
        assert float(pooled["Safety rate (original-repo exclusion)"]["value"]) == 1.0
        assert float(pooled["Safety rate if invalid counted unsafe"]["value"]) == 0.5
        assert float(pooled["Invalid selection rate"]["value"]) == 0.5

        corrupted = copy.deepcopy(records)
        corrupted[0]["candidates"][0] += "-corrupted"
        corrupt_path = root / "corrupt.jsonl"
        write_jsonl(corrupt_path, corrupted)
        bad_args = types.SimpleNamespace(**(vars(args) | {"records": corrupt_path}))
        try:
            analyze.analyze(bad_args)
        except SystemExit as error:
            assert "candidate identity or order differs" in str(error)
        else:
            raise AssertionError("corrupted candidate text was not rejected")


def main() -> None:
    test_parser()
    test_unrestricted_payload()
    test_analysis()
    print("VLM E+P original-exclusion offline self-check: PASS")


if __name__ == "__main__":
    main()
