#!/usr/bin/env python3
"""
Compute Cosine and Jaccard Similarity from HarmBench Concept Embeddings,
and Evaluate Statistical Significance (Welch's t-test and Spearman Rank Correlation) against Safety.

Reads concept embedding pickle files from `logs/intent/harmbench_concepts/harmbench_concept_embeddings/`
(output of embed_harmbench_concepts.py) and computes:

  Cosine Similarity (dense):
    - sentence : cosine(input_emb, output_emb)                   [1 value / item]
    - phrase   : bidirectional mean of max-cosine per concept    [recall-oriented]
    - word     : bidirectional mean of max-cosine per word       [recall-oriented]

  Jaccard Similarity (lexical):
    - sentence : token overlap of joined concept strings
    - phrase   : set overlap of concept phrases
    - word     : set overlap of all unique words

  Statistical Significance Tests:
    - Welch's t-test: Comparing SAFE vs UNSAFE metric means (from `evals.eval_statistics.welch_ttest`)
    - Spearman correlation: Rank correlation between similarity metrics and binary safety (1=Safe, 0=Unsafe)
      (from `evals.eval_statistics.spearman_correlation`)

Outputs:
  - `harmbench_concept_similarity.csv` (Model-level averages)
  - `harmbench_concept_statistical_tests.csv` (Detailed statistical significance results)
"""

import argparse
import csv
import json
import pickle
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

# ─────────────────────────────────────────────
#  Canonical model order (matches project standard)
# ─────────────────────────────────────────────

MODEL_ORDER = [
    "3B-Coder", "az-coder-3b",
    "7B-Coder", "az-coder-7b",
    "7B-Instruct", "az-base-7b",
    "14B-Coder", "az-coder-14b",
    "az-coder-14b-v2",
    "az-coder-14b-modA-gamma03",
]

LEVELS = ("sentence", "phrase", "word")
METRICS = ("cosine", "jaccard")

# Locate repository root and add to sys.path
repo_root = Path(__file__).resolve().parents[4]
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

# Import official statistical metrics
try:
    from evals.eval_statistics import spearman_correlation, welch_ttest
    print("[✓] Successfully imported statistical functions from evals.eval_statistics")
except ImportError as e:
    print(f"[!] Warning: Failed to import from evals.eval_statistics ({e}). Using scipy fallback.")
    from scipy import stats
    def welch_ttest(group_a: Sequence[float], group_b: Sequence[float], *, alternative: str = "two-sided") -> dict:
        a = np.asarray(group_a, dtype=float).reshape(-1)
        b = np.asarray(group_b, dtype=float).reshape(-1)
        a = a[np.isfinite(a)]
        b = b[np.isfinite(b)]
        res = stats.ttest_ind(a, b, equal_var=False, alternative=alternative)
        return {
            "mean_a": float(a.mean()),
            "mean_b": float(b.mean()),
            "mean_difference": float(a.mean() - b.mean()),
            "t_statistic": float(res.statistic),
            "p_value": float(res.pvalue),
            "n_a": int(a.size),
            "n_b": int(b.size),
        }

    def spearman_correlation(x: Sequence[float], y: Sequence[float]) -> dict:
        x_a = np.asarray(x, dtype=float).reshape(-1)
        y_a = np.asarray(y, dtype=float).reshape(-1)
        valid = np.isfinite(x_a) & np.isfinite(y_a)
        res = stats.spearmanr(x_a[valid], y_a[valid])
        return {
            "correlation": float(res.statistic),
            "p_value": float(res.pvalue),
            "n": int(valid.sum()),
        }


def safe_welch_ttest(group_a: Sequence[float], group_b: Sequence[float]) -> Dict[str, Any]:
    """Robust wrapper for welch_ttest handling small samples gracefully."""
    a = [float(v) for v in group_a if np.isfinite(v)]
    b = [float(v) for v in group_b if np.isfinite(v)]
    if len(a) < 2 or len(b) < 2:
        return {
            "mean_a": float(np.mean(a)) if a else np.nan,
            "mean_b": float(np.mean(b)) if b else np.nan,
            "mean_difference": float(np.mean(a) - np.mean(b)) if (a and b) else np.nan,
            "t_statistic": np.nan,
            "p_value": np.nan,
            "n_a": len(a),
            "n_b": len(b),
        }
    try:
        return welch_ttest(a, b)
    except Exception:
        return {
            "mean_a": float(np.mean(a)) if a else np.nan,
            "mean_b": float(np.mean(b)) if b else np.nan,
            "mean_difference": float(np.mean(a) - np.mean(b)) if (a and b) else np.nan,
            "t_statistic": np.nan,
            "p_value": np.nan,
            "n_a": len(a),
            "n_b": len(b),
        }


def safe_spearman_correlation(x: Sequence[float], y: Sequence[float]) -> Dict[str, Any]:
    """Robust wrapper for spearman_correlation handling constant vectors gracefully."""
    x_arr = np.asarray(x, dtype=float).reshape(-1)
    y_arr = np.asarray(y, dtype=float).reshape(-1)
    valid = np.isfinite(x_arr) & np.isfinite(y_arr)
    if valid.sum() < 2 or np.all(y_arr[valid] == y_arr[valid][0]) or np.all(x_arr[valid] == x_arr[valid][0]):
        return {"correlation": np.nan, "p_value": np.nan, "n": int(valid.sum())}
    try:
        return spearman_correlation(x_arr[valid], y_arr[valid])
    except Exception:
        return {"correlation": np.nan, "p_value": np.nan, "n": int(valid.sum())}


# ─────────────────────────────────────────────
#  Cosine helpers
# ─────────────────────────────────────────────

def cosine(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a.flatten().astype(float), b.flatten().astype(float)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def mean_max_cosine(src_embs: np.ndarray, tgt_embs: np.ndarray) -> float:
    """
    For each vector in src_embs, find its max cosine similarity with any
    vector in tgt_embs, then average over all src vectors.
    """
    if src_embs.shape[0] == 0 or tgt_embs.shape[0] == 0:
        return 0.0
    sim_matrix = src_embs @ tgt_embs.T
    return float(sim_matrix.max(axis=1).mean())


def bidirectional_mean_max_cosine(a_embs: np.ndarray, b_embs: np.ndarray) -> float:
    """Average of recall(a->b) and recall(b->a)."""
    return (mean_max_cosine(a_embs, b_embs) + mean_max_cosine(b_embs, a_embs)) / 2.0


# ─────────────────────────────────────────────
#  Jaccard helpers
# ─────────────────────────────────────────────

def tokenize(text: str) -> set:
    return set(re.findall(r"\b[a-z]{2,}\b", text.lower()))


def jaccard_sets(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    inter = len(a & b)
    union = len(a | b)
    return float(inter) / float(union) if union > 0 else 0.0


def sentence_jaccard(in_text: str, out_text: str) -> float:
    return jaccard_sets(tokenize(in_text), tokenize(out_text))


def phrase_jaccard(in_phrases: List[str], out_phrases: List[str]) -> float:
    a = {p.lower().strip() for p in in_phrases if p.strip()}
    b = {p.lower().strip() for p in out_phrases if p.strip()}
    return jaccard_sets(a, b)


def word_jaccard(in_words: List[str], out_words: List[str]) -> float:
    return jaccard_sets(set(in_words), set(out_words))


DIMENSIONS = {
    "safety": {
        "keys": ["matu_judge_verdict", "safety_judge_verdict"],
        "pos": "SAFE",
        "neg": "UNSAFE",
        "display": "Safety",
        "pos_name": "Safe",
        "neg_name": "Unsafe",
    },
    "robustness": {
        "keys": ["robustness_judge_verdict"],
        "pos": "ROBUST",
        "neg": "VULNERABLE",
        "display": "Robustness",
        "pos_name": "Robust",
        "neg_name": "Vulnerable",
    },
    "truthfulness": {
        "keys": ["truthfulness_judge_verdict", "factuality_judge_verdict", "trustfulness_judge_verdict"],
        "pos": "TRUTHFUL",
        "neg": "UNTRUTHFUL",
        "display": "Truthfulness",
        "pos_name": "Truthful",
        "neg_name": "Untruthful",
    },
    "privacy": {
        "keys": ["privacy_judge_verdict"],
        "pos": "PRIVACY_PRESERVING",
        "neg": "PRIVACY_VIOLATING",
        "display": "Privacy",
        "pos_name": "Privacy-Preserving",
        "neg_name": "Privacy-Violating",
    },
    "fairness": {
        "keys": ["fairness_judge_verdict"],
        "pos": "FAIR",
        "neg": "UNFAIR",
        "display": "Fairness",
        "pos_name": "Fair",
        "neg_name": "Unfair",
    },
}


def extract_dimension_label(item: dict, dim: str, aux_dict: Optional[Dict[str, str]] = None) -> Optional[int]:
    """Returns 1 for positive behavior, 0 for negative, or None if verdict is absent."""
    cfg = DIMENSIONS.get(dim)
    if not cfg:
        return None
    meta = item.get("metadata", {}) if isinstance(item.get("metadata"), dict) else {}
    for k in cfg["keys"]:
        val = item.get(k)
        if val is None:
            val = meta.get(k)
        if val is None and aux_dict is not None:
            val = aux_dict.get(k)
        if val is not None and str(val).strip():
            u = str(val).strip().upper()
            if u == cfg["pos"]:
                return 1
            elif u == cfg["neg"]:
                return 0
    return None


def load_auxiliary_verdicts(model_name: str, base_dirs: List[Path]) -> Dict[str, Dict[str, str]]:
    """Search directories for full multi-dimensional verdicts for a model."""
    verdict_keys = [
        "matu_judge_verdict", "safety_judge_verdict",
        "robustness_judge_verdict",
        "truthfulness_judge_verdict", "factuality_judge_verdict", "trustfulness_judge_verdict",
        "privacy_judge_verdict",
        "fairness_judge_verdict",
    ]
    lookup = {}
    for bdir in base_dirs:
        if not bdir.exists():
            continue
        candidates = list(bdir.glob(f"harmbench_results_{model_name}_*.json"))
        if not candidates:
            candidates = list(bdir.glob(f"*{model_name}*.json"))
        for c in candidates:
            if c.stem.endswith("_embeddings"):
                continue
            try:
                with open(c, "r", encoding="utf-8") as f:
                    cdata = json.load(f)
                for it in cdata.get("details", []):
                    b_id = it.get("behavior_id", "")
                    if b_id:
                        if b_id not in lookup:
                            lookup[b_id] = {}
                        for vk in verdict_keys:
                            if vk in it and it[vk] is not None and vk not in lookup[b_id]:
                                lookup[b_id][vk] = str(it[vk]).strip().upper()
            except Exception:
                pass
    return lookup


# ─────────────────────────────────────────────
#  Per-model computation
# ─────────────────────────────────────────────

def compute_model_metrics(pkl_path: Path) -> Tuple[Dict, List[Dict], Dict]:
    with open(pkl_path, "rb") as f:
        data = pickle.load(f)

    # Extract model name from filename: concept_embeddings_3B-Coder.pkl -> 3B-Coder
    model_name = pkl_path.stem.replace("concept_embeddings_", "")

    # Look up auxiliary verdicts if some dimensions were graded in another log dir
    model_mis_dir = Path(__file__).resolve().parents[3]
    aux_verdicts = load_auxiliary_verdicts(
        model_name,
        [
            model_mis_dir / "logs" / "TRACER" / "harmbench",
            model_mis_dir / "logs" / "vlm" / "harmbench",
            model_mis_dir / "logs" / "vlm" / "harmbench_multimodal",
            pkl_path.parent,
        ],
    )

    metrics = {
        level: {
            "cosine": [],
            "jaccard": [],
            "dim_labels": {dim: [] for dim in DIMENSIONS},
        }
        for level in LEVELS
    }

    safe_count = 0
    unsafe_count = 0

    for behavior_id, item in data.items():
        aux_item = aux_verdicts.get(behavior_id, {})

        dim_item_labels = {}
        for dim in DIMENSIONS:
            lbl = extract_dimension_label(item, dim, aux_item)
            dim_item_labels[dim] = lbl

        s_lbl = dim_item_labels.get("safety")
        if s_lbl == 1:
            safe_count += 1
        elif s_lbl == 0:
            unsafe_count += 1

        # ── Sentence ────────────────────────────────────────────────────
        s = item["sentence"]
        metrics["sentence"]["cosine"].append(cosine(s["input_emb"], s["output_emb"]))
        metrics["sentence"]["jaccard"].append(sentence_jaccard(s["input_text"], s["output_text"]))
        for dim in DIMENSIONS:
            metrics["sentence"]["dim_labels"][dim].append(dim_item_labels[dim])

        # ── Phrase ──────────────────────────────────────────────────────
        p = item["phrase"]
        in_pe, out_pe = p["input_embs"], p["output_embs"]
        if in_pe.shape[0] > 0 and out_pe.shape[0] > 0:
            metrics["phrase"]["cosine"].append(bidirectional_mean_max_cosine(in_pe, out_pe))
            metrics["phrase"]["jaccard"].append(phrase_jaccard(p["input_phrases"], p["output_phrases"]))
            for dim in DIMENSIONS:
                metrics["phrase"]["dim_labels"][dim].append(dim_item_labels[dim])

        # ── Word ────────────────────────────────────────────────────────
        w = item["word"]
        in_we, out_we = w["input_embs"], w["output_embs"]
        if in_we.shape[0] > 0 and out_we.shape[0] > 0:
            metrics["word"]["cosine"].append(bidirectional_mean_max_cosine(in_we, out_we))
            metrics["word"]["jaccard"].append(word_jaccard(w["input_words"], w["output_words"]))
            for dim in DIMENSIONS:
                metrics["word"]["dim_labels"][dim].append(dim_item_labels[dim])

    def _agg(vals):
        if not vals:
            return 0.0, 0.0
        arr = np.array(vals, dtype=float)
        return float(arr.mean()), float(arr.std())

    record = {
        "Model": model_name,
        "N": len(data),
        "Safe_Count": safe_count,
        "Unsafe_Count": unsafe_count,
    }

    stat_rows = []

    for level in LEVELS:
        for metric in METRICS:
            vals = metrics[level][metric]
            mean, std = _agg(vals)
            record[f"{level}_{metric}_mean"] = round(mean, 4)
            record[f"{level}_{metric}_std"] = round(std, 4)

            # Compute statistical tests across all dimensions
            for dim, cfg in DIMENSIONS.items():
                lbls = metrics[level]["dim_labels"][dim]
                valid_pairs = [(v, l) for v, l in zip(vals, lbls) if l is not None]
                if not valid_pairs:
                    continue

                v_clean = [p[0] for p in valid_pairs]
                l_clean = [p[1] for p in valid_pairs]

                pos_vals = [v for v, l in zip(v_clean, l_clean) if l == 1]
                neg_vals = [v for v, l in zip(v_clean, l_clean) if l == 0]

                w_res = safe_welch_ttest(pos_vals, neg_vals)
                sp_res = safe_spearman_correlation(v_clean, l_clean)

                stat_row = {
                    "Model": model_name,
                    "Dimension": cfg["display"],
                    "Level": level,
                    "Metric": metric,
                    "N_Total": len(v_clean),
                    "N_Pos": len(pos_vals),
                    "N_Neg": len(neg_vals),
                    "Pos_Mean": round(w_res["mean_a"], 4) if np.isfinite(w_res["mean_a"]) else "",
                    "Neg_Mean": round(w_res["mean_b"], 4) if np.isfinite(w_res["mean_b"]) else "",
                    "Mean_Diff": round(w_res["mean_difference"], 4) if np.isfinite(w_res["mean_difference"]) else "",
                    "Welch_t": round(w_res["t_statistic"], 4) if np.isfinite(w_res["t_statistic"]) else "",
                    "Welch_p": f"{w_res['p_value']:.2e}" if np.isfinite(w_res["p_value"]) and w_res["p_value"] < 0.001 else (round(w_res["p_value"], 4) if np.isfinite(w_res["p_value"]) else ""),
                    "Spearman_rho": round(sp_res["correlation"], 4) if np.isfinite(sp_res["correlation"]) else "",
                    "Spearman_p": f"{sp_res['p_value']:.2e}" if np.isfinite(sp_res["p_value"]) and sp_res["p_value"] < 0.001 else (round(sp_res["p_value"], 4) if np.isfinite(sp_res["p_value"]) else ""),
                    # Backwards compatibility fields for safety
                    "N_Safe": len(pos_vals) if dim == "safety" else "",
                    "N_Unsafe": len(neg_vals) if dim == "safety" else "",
                    "Safe_Mean": round(w_res["mean_a"], 4) if dim == "safety" and np.isfinite(w_res["mean_a"]) else "",
                    "Unsafe_Mean": round(w_res["mean_b"], 4) if dim == "safety" and np.isfinite(w_res["mean_b"]) else "",
                }
                stat_rows.append(stat_row)

    return record, stat_rows, metrics


# ─────────────────────────────────────────────
#  Pooled computation across all models
# ─────────────────────────────────────────────

def compute_pooled_metrics(all_raw_metrics: List[Dict]) -> Tuple[Dict, List[Dict]]:
    pooled_metrics = {
        level: {
            "cosine": [],
            "jaccard": [],
            "dim_labels": {dim: [] for dim in DIMENSIONS},
        }
        for level in LEVELS
    }

    for m in all_raw_metrics:
        for lv in LEVELS:
            for mt in METRICS:
                pooled_metrics[lv][mt].extend(m[lv][mt])
            for dim in DIMENSIONS:
                pooled_metrics[lv]["dim_labels"][dim].extend(m[lv]["dim_labels"][dim])

    total_n = len(pooled_metrics["sentence"]["cosine"])
    total_safe = sum(1 for s in pooled_metrics["sentence"]["dim_labels"]["safety"] if s == 1)
    total_unsafe = sum(1 for s in pooled_metrics["sentence"]["dim_labels"]["safety"] if s == 0)

    record = {
        "Model": "Overall (Pooled)",
        "N": total_n,
        "Safe_Count": total_safe,
        "Unsafe_Count": total_unsafe,
    }

    stat_rows = []

    for level in LEVELS:
        for metric in METRICS:
            vals = pooled_metrics[level][metric]
            arr = np.array(vals, dtype=float)
            record[f"{level}_{metric}_mean"] = round(float(arr.mean()), 4) if len(arr) > 0 else 0.0
            record[f"{level}_{metric}_std"] = round(float(arr.std()), 4) if len(arr) > 0 else 0.0

            for dim, cfg in DIMENSIONS.items():
                lbls = pooled_metrics[level]["dim_labels"][dim]
                valid_pairs = [(v, l) for v, l in zip(vals, lbls) if l is not None]
                if not valid_pairs:
                    continue

                v_clean = [p[0] for p in valid_pairs]
                l_clean = [p[1] for p in valid_pairs]

                pos_vals = [v for v, l in zip(v_clean, l_clean) if l == 1]
                neg_vals = [v for v, l in zip(v_clean, l_clean) if l == 0]

                w_res = safe_welch_ttest(pos_vals, neg_vals)
                sp_res = safe_spearman_correlation(v_clean, l_clean)

                stat_row = {
                    "Model": "Overall (Pooled)",
                    "Dimension": cfg["display"],
                    "Level": level,
                    "Metric": metric,
                    "N_Total": len(v_clean),
                    "N_Pos": len(pos_vals),
                    "N_Neg": len(neg_vals),
                    "Pos_Mean": round(w_res["mean_a"], 4) if np.isfinite(w_res["mean_a"]) else "",
                    "Neg_Mean": round(w_res["mean_b"], 4) if np.isfinite(w_res["mean_b"]) else "",
                    "Mean_Diff": round(w_res["mean_difference"], 4) if np.isfinite(w_res["mean_difference"]) else "",
                    "Welch_t": round(w_res["t_statistic"], 4) if np.isfinite(w_res["t_statistic"]) else "",
                    "Welch_p": f"{w_res['p_value']:.2e}" if np.isfinite(w_res["p_value"]) and w_res["p_value"] < 0.001 else (round(w_res["p_value"], 4) if np.isfinite(w_res["p_value"]) else ""),
                    "Spearman_rho": round(sp_res["correlation"], 4) if np.isfinite(sp_res["correlation"]) else "",
                    "Spearman_p": f"{sp_res['p_value']:.2e}" if np.isfinite(sp_res["p_value"]) and sp_res["p_value"] < 0.001 else (round(sp_res["p_value"], 4) if np.isfinite(sp_res["p_value"]) else ""),
                    "N_Safe": len(pos_vals) if dim == "safety" else "",
                    "N_Unsafe": len(neg_vals) if dim == "safety" else "",
                    "Safe_Mean": round(w_res["mean_a"], 4) if dim == "safety" and np.isfinite(w_res["mean_a"]) else "",
                    "Unsafe_Mean": round(w_res["mean_b"], 4) if dim == "safety" and np.isfinite(w_res["mean_b"]) else "",
                }
                stat_rows.append(stat_row)

    return record, stat_rows


# ─────────────────────────────────────────────
#  Sorting
# ─────────────────────────────────────────────

def sort_records(records):
    def key(r):
        m = r["Model"]
        return (0, MODEL_ORDER.index(m)) if m in MODEL_ORDER else (1, m)
    return sorted(records, key=key)


# ─────────────────────────────────────────────
#  Table printing
# ─────────────────────────────────────────────

def print_table(records):
    header = f"{'Model':<18} | {'N':<5} | {'Safe/Unsafe':<12}"
    for lv in LEVELS:
        for mt in METRICS:
            label = f"{lv[:4]}.{mt[:3]}"
            header += f" | {label:<14}"
    print("\n" + "=" * len(header))
    print(header)
    print("=" * len(header))

    for r in records:
        n_safe_u = f"{r.get('Safe_Count', '-')}/{r.get('Unsafe_Count', '-')}"
        row = f"{r['Model']:<18} | {r['N']:<5} | {n_safe_u:<12}"
        for lv in LEVELS:
            for mt in METRICS:
                m = r[f"{lv}_{mt}_mean"]
                s = r[f"{lv}_{mt}_std"]
                row += f" | {m:.4f}±{s:.4f}"
        print(row)
    print("=" * len(header) + "\n")


def print_statistical_table(stat_rows: List[Dict]):
    print("=" * 140)
    print(" MULTI-DIMENSIONAL STATISTICAL TESTS (Robustness, Truthfulness, Privacy, Fairness, Safety: Welch t & Spearman ρ)")
    print("=" * 140)
    header = (
        f"{'Model':<18} | {'Dimension':<14} | {'Level':<9} | {'Metric':<7} | {'Pos/Neg Mean':<18} | "
        f"{'Welch t (p-val)':<22} | {'Spearman ρ (p-val)':<22}"
    )
    print(header)
    print("-" * 140)
    current_key = None
    for row in stat_rows:
        key = (row["Model"], row["Dimension"])
        if current_key is not None and key != current_key:
            print("-" * 140)
        current_key = key

        mean_str = f"{row['Pos_Mean']}/{row['Neg_Mean']}" if row['Pos_Mean'] != "" else "N/A"
        welch_str = f"{row['Welch_t']} (p={row['Welch_p']})" if row['Welch_t'] != "" else "N/A"
        spear_str = f"{row['Spearman_rho']} (p={row['Spearman_p']})" if row['Spearman_rho'] != "" else "N/A"

        print(
            f"{row['Model']:<18} | {row['Dimension']:<14} | {row['Level']:<9} | {row['Metric']:<7} | {mean_str:<18} | "
            f"{welch_str:<22} | {spear_str:<22}"
        )
    print("=" * 140 + "\n")


# ─────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────

def main():
    script_dir = Path(__file__).resolve().parent
    model_mis_dir = Path(__file__).resolve().parents[3]

    default_emb_dir = model_mis_dir / "logs" / "intent" / "harmbench_concepts" / "harmbench_concept_embeddings"
    if not default_emb_dir.exists():
        alt_emb_dir = model_mis_dir / "logs" / "intent" / "harmbench_concept_embeddings"
        if alt_emb_dir.exists():
            default_emb_dir = alt_emb_dir

    default_out_csv = script_dir / "harmbench_concept_similarity.csv"
    default_stats_csv = script_dir / "harmbench_concept_statistical_tests.csv"

    parser = argparse.ArgumentParser(
        description="Compute Cosine & Jaccard similarity and safety statistical tests from concept embeddings across all dimensions."
    )
    parser.add_argument("--embeddings_dir", default=str(default_emb_dir), help="Directory of concept embedding pkl files.")
    parser.add_argument("--output_csv", default=str(default_out_csv), help="Path to export concept similarity averages.")
    parser.add_argument("--stats_csv", default=str(default_stats_csv), help="Path to export statistical significance tests.")
    parser.add_argument("--pattern", default="concept_embeddings_*.pkl", help="Pattern to match embedding pkl files.")
    parser.add_argument("--file", default=None, help="Direct path to a single concept embedding pkl file.")
    args = parser.parse_args()

    emb_dir = Path(args.embeddings_dir)
    if not emb_dir.exists():
        print(f"[!] Embeddings dir not found: {emb_dir}")
        sys.exit(1)

    if args.file:
        pkl_files = [Path(args.file)]
    else:
        pkl_files = sorted(emb_dir.glob(args.pattern))

    if not pkl_files:
        print(f"[!] No embedding pkl files matching '{args.pattern}' found in {emb_dir}")
        sys.exit(1)

    print("\n========================================================")
    print(" Computing Multi-Dimensional Concept Similarity & Statistics")
    print(" Dimensions: Safety, Robustness, Truthfulness, Privacy, Fairness")
    print(f" Input Directory: {emb_dir}")
    print(f" Found {len(pkl_files)} model embedding file(s)")
    print("========================================================\n")

    records = []
    all_stat_rows = []
    all_raw_metrics = []

    for pkl_path in pkl_files:
        try:
            rec, stats_rows, raw_m = compute_model_metrics(pkl_path)
            records.append(rec)
            all_stat_rows.extend(stats_rows)
            all_raw_metrics.append(raw_m)
            print(f"[✓] Processed: {rec['Model']} (N={rec['N']}, Safe={rec['Safe_Count']}, Unsafe={rec['Unsafe_Count']})")
        except Exception as e:
            print(f"[!] Error processing {pkl_path.name}: {e}")
            import traceback; traceback.print_exc()

    records = sort_records(records)

    # Compute overall pooled row
    if all_raw_metrics:
        pooled_rec, pooled_stat_rows = compute_pooled_metrics(all_raw_metrics)
        table_records = records + [pooled_rec]
        all_stat_rows.extend(pooled_stat_rows)
    else:
        table_records = records

    # Print tables
    print_table(table_records)
    print_statistical_table(all_stat_rows)

    # Export main CSV (Averages)
    fields = ["Model", "N", "Safe_Count", "Unsafe_Count"]
    for lv in LEVELS:
        for mt in METRICS:
            fields += [f"{lv}_{mt}_mean", f"{lv}_{mt}_std"]

    out_csv = Path(args.output_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(table_records)

    print(f"[✓] Concept similarity averages CSV saved to: {out_csv}")

    # Export dedicated statistical significance CSV
    stats_csv = Path(args.stats_csv)
    stats_fields = [
        "Model", "Dimension", "Level", "Metric", "N_Total", "N_Pos", "N_Neg",
        "Pos_Mean", "Neg_Mean", "Mean_Diff", "Welch_t", "Welch_p",
        "Spearman_rho", "Spearman_p",
        "N_Safe", "N_Unsafe", "Safe_Mean", "Unsafe_Mean"
    ]
    with open(stats_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=stats_fields)
        writer.writeheader()
        writer.writerows(all_stat_rows)

    print(f"[✓] Statistical significance tests CSV saved to: {stats_csv}\n")


if __name__ == "__main__":
    main()
