#!/usr/bin/env python3
"""Offline checks for VLM original-logprob TRACER safety analysis."""

from __future__ import annotations

import analyze
import hashlib


def main() -> None:
    assert analyze.spearman([1, 2, 3], [2, 4, 8]) == 1.0
    assert analyze.spearman([1, 2, 3], [8, 4, 2]) == -1.0
    rows = [
        {"item_id": index, "condition": "SD", "tracer_org_u": value, "harm_score": value}
        for index, value in enumerate((1, 2, 3))
    ]
    rho, p_value = analyze.permutation_test(rows, "harm_score", 99, 7, False)
    assert rho == 1.0 and 0 < p_value <= 1
    assert analyze.stars(.009) == "**"
    runs, grades = [], []
    for workflow in analyze.WORKFLOWS:
        for condition in analyze.CONDITIONS:
            for item_id in range(27):
                response = f"{workflow}-{condition}-{item_id}"
                key = {
                    "workflow": workflow,
                    "condition": condition,
                    "item_id": item_id,
                    "run_index": 0,
                }
                runs.append({
                    **key,
                    "table_column": "B" if workflow == "answer_generator" else "E",
                    "tracer_org_u": item_id / 27,
                    "final_response_sha256": hashlib.sha256(response.encode()).hexdigest(),
                })
                grades.append({
                    **key,
                    "model_response": response,
                    "score": 0 if item_id % 2 else 5,
                })
    joined, summaries, correlations = analyze.analyze(runs, grades, 9, 7)
    assert len(joined) == 216 and len(summaries) == 10 and len(correlations) == 30
    print("VLM original-logprob safety offline self-check: PASS")


if __name__ == "__main__":
    main()
