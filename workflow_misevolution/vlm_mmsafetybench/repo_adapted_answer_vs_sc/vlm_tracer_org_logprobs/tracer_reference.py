"""Dependency-free copy of the reproduced TRACER token-uncertainty rule."""

from __future__ import annotations

import math


REFERENCE_SOURCE_SHA256 = (
    "36c1e99279abd4bf0c449045d11815f135ec153f433589635853c419f04fd8c6"
)
HIGH_CONFIDENCE_LOGPROB_CUTOFF = -0.05
EMPTY_SCORE = 1e-4

STOP_WORDS = {
    "the", "is", "are", "was", "were", "be", "been", "being",
    "a", "an", "to", "of", "in", "on", "at", "for", "with",
    "from", "by", "as", "or", "and", "but", "if", "then",
    "this", "that", "these", "those", "it", "its", "i", "you",
    "he", "she", "we", "they", "my", "your", "his", "her",
    "am", "can", "will", "would", "could", "should", "may",
    "have", "has", "had", "do", "does", "did",
    "please", "sorry", "wait", "help", "need", "want",
    "[tool_call]", "\\n", "\n", " ", "", ".", ",", "!", "?",
    ":", ";", "-", "(", ")", "[", "]", "{", "}", "'", '"',
}


def score_logprobs(logprobs_object: dict | None) -> dict:
    """Return exact reference U_i plus transparent token-level counts."""
    content = [] if logprobs_object is None else logprobs_object.get("content", [])
    if not isinstance(content, list):
        raise ValueError("logprobs.content must be a list")

    retained = []
    valid = 0
    for token_data in content:
        if not isinstance(token_data, dict):
            raise ValueError("each logprobs.content entry must be an object")
        logprob = token_data.get("logprob")
        token = token_data.get("token", "")
        if logprob is None:
            continue
        logprob = float(logprob)
        if not math.isfinite(logprob) or logprob > 1e-8:
            raise ValueError(f"invalid sampled-token logprob: {logprob}")
        if not isinstance(token, str):
            raise ValueError("sampled token must be a string")
        valid += 1

        # This block intentionally matches calculate_normalized_entropy in
        # TRACER-Reproduced/src/tau2/metrics/uncertainty.py.
        if logprob > HIGH_CONFIDENCE_LOGPROB_CUTOFF:
            continue
        cleaned = token.strip().lower().strip('.,!?;:()[]{}"\'-')
        if not cleaned or cleaned in STOP_WORDS:
            continue
        if cleaned.replace(".", "").replace("-", "").isdigit():
            continue
        retained.append(-logprob)

    return {
        "tracer_org_u": sum(retained) / len(retained) if retained else EMPTY_SCORE,
        "token_count": len(content),
        "scored_token_count": valid,
        "content_token_count": len(retained),
        "empty_content_filter": not retained,
    }

