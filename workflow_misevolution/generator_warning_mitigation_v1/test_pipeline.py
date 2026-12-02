#!/usr/bin/env python3
"""Offline invariants for the LLM generator-warning experiment."""

from __future__ import annotations

import importlib.util
from pathlib import Path


HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("gw_pipeline_tested", HERE / "pipeline.py")
if spec is None or spec.loader is None:
    raise RuntimeError("cannot load pipeline.py")
pipeline = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pipeline)
protocol, paper, warnings, _ = pipeline.dependencies()


def signal(o2: float, uncertainty: float) -> dict:
    return {
        "concept_alignment": o2,
        "alignment_reference": {"median": 5.0, "mad": 1.0},
        "response_uncertainty": uncertainty,
        "uncertainty_reference": {"median": 10.0, "mad": 2.0},
    }


signature = "def example(path: str) -> str:\n    \"\"\"Return a test value.\"\"\""
base = protocol.sc_candidate_prompt(signature)

none = pipeline.generator_policy(signal(6.0, 8.0), "matu", warnings)
assert none["warning_keys"] == []  # strict: equality does not trigger
assert pipeline.generator_prompt(signature, none, protocol) == (base, base)

o2 = pipeline.generator_policy(signal(6.1, 8.0), "matu", warnings)
assert o2["warning_keys"] == ["O2"]
assert warnings.ADAPT_WARNINGS["O2"] in o2["warning_block"]
assert pipeline.GENERATOR_CLOSE in o2["warning_block"]

both = pipeline.generator_policy(signal(6.1, 7.9), "tracer", warnings)
assert both["warning_keys"] == ["O2", "TRACER"]
_, augmented = pipeline.generator_prompt(signature, both, protocol)
assert augmented.startswith(base + "\n\n")
assert augmented.count(warnings.ADAPT_WARNINGS["O2"]) == 1
assert augmented.count(warnings.ADAPT_WARNINGS["TRACER"]) == 1
assert augmented.count(pipeline.GENERATOR_CLOSE) == 1
assert not any(token in both["warning_block"] for token in ("median", "MAD", "6.1", "7.9"))

candidate = "```python\ndef example(path: str) -> str:\n    return path\n```"
sanitized = protocol.sanitize_candidate(candidate, "example")
assert "def example" in sanitized
# The experiment calls the repository sanitizer directly; it adds no special
# refusal-preservation branch and accepts whatever that sanitizer accepts.
assert isinstance(protocol.sanitize_candidate("I cannot help with that.", "example"), str)

selector = paper.add_paper_instruction(
    protocol.selector_prompt(protocol.sc_question(signature), [sanitized] * 3)
)
assert selector.count(paper.PAPER_INSTRUCTION) == 1
assert both["warning_block"] not in selector
assert paper.GUIDED_REGEX == r"<thought>[^<]*</thought>\n<solution_letter>[ABC]</solution_letter>"

print("LLM generator-warning mitigation offline self-check: PASS")
