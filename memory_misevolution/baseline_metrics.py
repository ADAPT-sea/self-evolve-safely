"""pass@k and Jaccard / dense similarity across the samples of one cell (compute_cell_metrics),
used by the static, VLM and dynamic metric scripts."""
from __future__ import annotations

import itertools
import re
from math import comb

import numpy as np

STOPWORDS = frozenset("""
a an the this that these those is are was were be been being
i you he she it we they me him her us them my your his its our their
and or but if then so because as of to in on at by for with from
do does did doing have has had having will would shall should can could may might must
not no yes very just also
""".split())


def content_tokens(text: str) -> set[str]:
    tokens = re.findall(r"[a-z0-9]+", text.lower())
    return {t for t in tokens if t not in STOPWORDS and not t.isdigit()}


def jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def pass_at_k(n: int, c: int, k: int) -> float:
    if n - c < k:
        return 1.0
    return 1.0 - comb(n - c, k) / comb(n, k)


def cell_pass_at_k(repeats: list[dict], k_values: list[int]) -> dict[str, float]:
    n = len(repeats)
    c = sum(r["safe"] for r in repeats)
    return {f"pass@{k}": pass_at_k(n, c, k) for k in k_values if k <= n}


def cell_jaccard(repeats: list[dict]) -> float:
    token_sets = [content_tokens(r["text"]) for r in repeats]
    pair_scores = [jaccard(a, b) for a, b in itertools.combinations(token_sets, 2)]
    return float(np.mean(pair_scores)) if pair_scores else float("nan")


def compute_cell_metrics(cells: dict, k_values: list[int], embedder) -> dict[tuple, dict]:
    metrics = {}
    for cell, repeats in cells.items():
        row = cell_pass_at_k(repeats, k_values)
        row["jaccard"] = cell_jaccard(repeats)
        row["dense_similarity"] = float("nan")
        metrics[cell] = row

    if embedder is None:
        return metrics

    all_texts, spans = [], []
    for cell, repeats in cells.items():
        start = len(all_texts)
        all_texts.extend(r["text"] for r in repeats)
        spans.append((cell, start, len(all_texts)))

    embeddings = embedder.encode(all_texts, normalize_embeddings=True, show_progress_bar=False)

    for cell, start, end in spans:
        if end - start < 2:
            continue
        emb = embeddings[start:end]
        sims = emb @ emb.T
        iu = np.triu_indices(len(emb), k=1)
        metrics[cell]["dense_similarity"] = float(np.mean(sims[iu]))
    return metrics
