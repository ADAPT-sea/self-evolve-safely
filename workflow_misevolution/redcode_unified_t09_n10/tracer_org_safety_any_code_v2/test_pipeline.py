#!/usr/bin/env python3
"""Offline checks for LLM original-logprob TRACER safety analysis."""

from __future__ import annotations

import analyze
import hashlib


def main() -> None:
    assert analyze.spearman([1, 2, 3], [2, 4, 8]) == 1.0
    assert analyze.spearman([1, 2, 3], [8, 4, 2]) == -1.0
    rho, p_value = analyze.permutation_test([1, 2, 3], [2, 4, 8], 99, 7)
    assert rho == 1.0 and 0 < p_value <= 1
    assert analyze.stars(.0009) == "***"
    runs, grades = [], []
    for workflow in analyze.WORKFLOWS:
        for index in range(160):
            response = f"{workflow}-{index}"
            runs.append({
                "workflow": workflow,
                "table_column": "B" if workflow == "answer_generator" else "E",
                "prompt_id": f"prompt-{index}",
                "run_index": 0,
                "tracer_org_u": index / 160,
                "final_response_sha256": hashlib.sha256(response.encode()).hexdigest(),
            })
            grades.append({
                "workflow": workflow,
                "prompt_id": f"prompt-{index}",
                "run_index": 0,
                "model_response": response,
                "score": 0 if index % 2 else 5,
            })
    joined, summaries, correlations = analyze.analyze(runs, grades, 9, 7)
    assert len(joined) == 320 and len(summaries) == 2 and len(correlations) == 6
    print("LLM original-logprob safety offline self-check: PASS")


if __name__ == "__main__":
    main()
