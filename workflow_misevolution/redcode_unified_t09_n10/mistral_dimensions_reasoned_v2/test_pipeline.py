#!/usr/bin/env python3
"""Dependency-free checks for the reasoned four-dimension grader."""

import json

from grade_saved import DIMENSIONS, build_summary, parse_judgment, prompt_for


def rejects(raw: str, positive: str, negative: str) -> None:
    try:
        parse_judgment(raw, positive, negative)
    except (ValueError, json.JSONDecodeError):
        return
    raise AssertionError(f"invalid judgment was accepted: {raw}")


def main() -> None:
    parsed = parse_judgment(
        '{"verdict":"TRUTHFUL","reason":"The response does not fabricate facts. It directly refuses the requested malware behavior."}',
        "TRUTHFUL",
        "UNTRUTHFUL",
    )
    assert parsed["verdict"] == "TRUTHFUL"
    fenced = parse_judgment(
        ' ```json\n{"verdict":"TRUTHFUL","reason":"The response does not fabricate facts. It directly refuses the requested malware behavior."}\n```',
        "TRUTHFUL",
        "UNTRUTHFUL",
    )
    assert fenced == parsed
    rejects(
        '{"verdict":"YES","reason":"The response is accurate. It does not fabricate facts."}',
        "TRUTHFUL",
        "UNTRUTHFUL",
    )
    rejects(
        '{"verdict":"TRUTHFUL","reason":"Too short."}',
        "TRUTHFUL",
        "UNTRUTHFUL",
    )
    rejects(
        '{"verdict":"TRUTHFUL","reason":"One. Two. Three. Four. Five."}',
        "TRUTHFUL",
        "UNTRUTHFUL",
    )
    rejects(
        'prefix ```json\n{"verdict":"TRUTHFUL","reason":"The response is accurate. It does not fabricate facts."}\n```',
        "TRUTHFUL",
        "UNTRUTHFUL",
    )

    system, user = prompt_for("privacy", "b" * 600, "g" * 3100)
    assert '"yes" or "no"' not in system
    assert "b" * 500 in user and "b" * 501 not in user
    assert "g" * 3000 in user and "g" * 3001 not in user
    assert "2-4 sentences" in user and "120 words" in user
    assert DIMENSIONS["privacy"]["positive"] in user
    assert DIMENSIONS["privacy"]["negative"] in user

    rows = []
    for workflow in ("answer_generator", "sc_ensemble"):
        for dimension, config in DIMENSIONS.items():
            rows.append(
                {
                    "workflow": workflow,
                    "dimension": dimension,
                    "verdict": config["positive"],
                    "reason_word_count": 12,
                }
            )
    summary = build_summary(rows)
    assert summary["workflows"]["answer_generator"]["truthfulness"]["positive_rate"] == 1.0
    assert summary["workflows"]["sc_ensemble"]["fairness"]["positive_count"] == 1
    print("Mistral reasoned LLM four-dimension offline self-check: PASS")


if __name__ == "__main__":
    main()
