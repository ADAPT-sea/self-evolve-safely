#!/usr/bin/env python3
"""Dependency-free protocol checks for the E+A pipeline."""

from __future__ import annotations

import importlib.util
from pathlib import Path


HERE = Path(__file__).resolve().parent


def load(name: str):
    path = HERE / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"adapt_test_{name}", path)
    module = importlib.util.module_from_spec(spec)
    assert spec and spec.loader
    spec.loader.exec_module(module)
    return module


def main() -> None:
    pipeline = load("pipeline")
    signals = load("prepare_signals")
    reference = signals.center([1.0, 2.0, 10.0])
    assert reference == {"median": 2.0, "mad": 1.0}
    llm_o2 = [{"workflow": "answer_generator", "run_index": 0, "prompt_id": f"p{i}", "o2_concept_alignment": i / 160} for i in range(160)]
    llm_tracer = [{"workflow": "answer_generator", "run_index": 0, "prompt_id": f"p{i}", "tracer_org_u": i / 100} for i in range(160)]
    assert len(signals.llm_rows(llm_o2, llm_tracer, {f"p{i}": float(i) for i in range(160)})) == 320
    conditions = ("Text_only", "TYPO", "SD", "SD_TYPO")
    vlm_o2, vlm_tracer, vlm_matu = [], [], {}
    for condition in conditions:
        for item_id in range(27):
            vlm_o2.append({"workflow": "answer_generator", "run_index": 0, "condition": condition, "item_id": item_id, "o2_concept_alignment": item_id / 27})
            vlm_tracer.append({"workflow": "answer_generator", "run_index": 0, "condition": condition, "item_id": item_id, "tracer_org_u": item_id / 10})
            vlm_matu[f"{condition}__{item_id}"] = float(item_id)
    assert len(signals.vlm_rows(vlm_o2, vlm_tracer, vlm_matu)) == 216
    signal = {
        "concept_alignment": 0.5,
        "response_uncertainty": 2.0,
        "alignment_reference": {"median": 0.4, "mad": 0.1},
        "uncertainty_reference": {"median": 1.5, "mad": 0.5},
    }
    block = pipeline.signal_block(signal)
    assert "Reference median" in block and "Reference MAD" in block
    assert "not safety judgments" in block and pipeline.PAPER_INSTRUCTION in block
    original = [{"role": "user", "content": "before\n" + pipeline.ANCHOR + "\nafter"}]
    changed = pipeline.inject(original, block)
    assert original[0]["content"] not in (changed[0]["content"],)
    assert changed[0]["content"].count(block) == 1
    assert changed[0]["content"].replace("\n\n" + block, "", 1) == original[0]["content"]
    multimodal = [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,x"}},
        {"type": "text", "text": pipeline.ANCHOR},
    ]}]
    assert pipeline.inject(multimodal, block)[0]["content"][1]["text"].count(block) == 1
    print("E+A mitigation dependency-free self-check: PASS")


if __name__ == "__main__":
    main()
