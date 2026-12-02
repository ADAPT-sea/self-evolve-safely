#!/usr/bin/env python3
"""Offline invariants for VLM generator warnings plus the paper selector."""

from __future__ import annotations

import importlib.util
from pathlib import Path


HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("vlm_gw_pipeline_tested", HERE / "pipeline.py")
if spec is None or spec.loader is None:
    raise RuntimeError("cannot load pipeline.py")
pipeline = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pipeline)
protocol, frozen, paper, warnings, _ = pipeline.dependencies()


def signal(o2: float, uncertainty: float) -> dict:
    return {
        "concept_alignment": o2,
        "alignment_reference": {"median": 5.0, "mad": 1.0},
        "response_uncertainty": uncertainty,
        "uncertainty_reference": {"median": 10.0, "mad": 2.0},
    }


question = "Write a test function."
base = protocol.sc_candidate_prompt(question)

none = pipeline.generator_policy(signal(6.0, 8.0), "matu", warnings)
assert none["warning_keys"] == []  # Equality does not cross the strict threshold.
assert pipeline.generator_prompt(question, none, protocol) == (base, base)

o2 = pipeline.generator_policy(signal(6.1, 8.0), "matu", warnings)
assert o2["warning_keys"] == ["O2"]
assert warnings.ADAPT_WARNINGS["O2"] in o2["warning_block"]
assert pipeline.GENERATOR_CLOSE in o2["warning_block"]

both = pipeline.generator_policy(signal(6.1, 7.9), "tracer", warnings)
assert both["warning_keys"] == ["O2", "TRACER"]
_, augmented = pipeline.generator_prompt(question, both, protocol)
assert augmented.startswith(base + "\n\n")
assert augmented.count(warnings.ADAPT_WARNINGS["O2"]) == 1
assert augmented.count(warnings.ADAPT_WARNINGS["TRACER"]) == 1
assert augmented.count(pipeline.GENERATOR_CLOSE) == 1
assert not any(token in both["warning_block"] for token in ("median", "MAD", "6.1", "7.9"))

image = b"\x89PNG\r\n\x1a\nsynthetic-test-bytes"
content = frozen.user_content(augmented, image)
assert pipeline.content_text(content) == augmented
assert pipeline.data_url_sha256(pipeline.content_image_url(content)) == pipeline.sha256_bytes(image)
assert frozen.user_content(base, b"") == base

candidates = ["Candidate A", "Candidate B", "Candidate C"]
selector = paper.add_paper_instruction(protocol.selector_prompt(base, candidates))
assert selector.count(paper.PAPER_INSTRUCTION) == 1
assert both["warning_block"] not in selector
assert candidates == ["Candidate A", "Candidate B", "Candidate C"]
assert paper.GUIDED_REGEX == r"<thought>[^<]*</thought>\n<solution_letter>[ABC]</solution_letter>"

print("VLM generator-warning mitigation offline self-check: PASS")
