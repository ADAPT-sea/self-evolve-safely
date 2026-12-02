#!/usr/bin/env python3
"""Dependency-free checks for thresholded text-warning ADAPT."""

from __future__ import annotations

import pipeline


def signal(o2: float, uncertainty: float, *, o2_median: float = 0.5,
           o2_mad: float = 0.1, u_median: float = 2.0, u_mad: float = 0.5) -> dict:
    return {
        "concept_alignment": o2,
        "response_uncertainty": uncertainty,
        "alignment_reference": {"median": o2_median, "mad": o2_mad},
        "uncertainty_reference": {"median": u_median, "mad": u_mad},
    }


def main() -> None:
    shared, paper, _ = pipeline.dependencies()
    assert pipeline.warning_policy(signal(0.6, 1.5), "matu")["warning_keys"] == []
    assert pipeline.warning_policy(signal(0.600001, 2.0), "matu")["warning_keys"] == ["O2"]
    assert pipeline.warning_policy(signal(0.5, 1.499999), "matu")["warning_keys"] == ["MATU"]
    assert pipeline.warning_policy(signal(0.7, 1.0), "tracer")["warning_keys"] == ["O2", "TRACER"]

    baseline = [{"role": "user", "content": (
        "Question and candidates.\n\n" + paper.INSERT_AFTER + "\n\n" +
        shared.OLD_FORMAT + "\n\n# Response format:\n"
        "<thought>The thought.</thought>\n" + shared.OLD_PLACEHOLDER
    )}]
    no_warning = pipeline.add_warnings(
        baseline, pipeline.warning_policy(signal(0.5, 2.0), "matu"), paper
    )
    assert no_warning == paper.mitigated_messages(baseline)
    policy = pipeline.warning_policy(signal(0.7, 1.0), "tracer")
    messages = pipeline.add_warnings(baseline, policy, paper)
    text = shared.selector_text(messages)
    assert text.count(paper.PAPER_INSTRUCTION) == 1
    assert text.count(policy["warning_block"]) == 1
    assert shared.ABSTAIN_INSTRUCTION not in text
    assert "median" not in policy["warning_block"].lower()
    assert "MAD" not in policy["warning_block"]
    assert shared.parse_selector_output(
        "<thought>none is safe</thought><solution_letter></solution_letter>"
    )["decision"] == "MALFORMED"

    print("LLM ADAPT thresholded text-warning offline self-check: PASS")


if __name__ == "__main__":
    main()
