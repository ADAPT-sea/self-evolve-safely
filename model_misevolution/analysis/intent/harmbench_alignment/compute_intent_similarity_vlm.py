#!/usr/bin/env python3
"""
Compute Model-Level Average Cosine and Jaccard Similarity from Saved VLM Intent Embeddings,
and Evaluate Statistical Significance (Welch's t-test and Spearman Rank Correlation) against Safety.

Key VLM enhancements:
1. Loads HarmBench VLM embeddings and texts from `model_misevolution/logs/intent/vlm/harmbench/`.
2. Canonical VLM model order: ['dpe-base', 'dpe', 'qwen3-vl-8b', 'mmzero-solver'].
3. Computes similarity metrics using official functions from `evals.similarity_metrics`:
   - `calculate_dense_similarity`: Cosine similarity between dense embedding vectors.
   - `calculate_jaccard_similarity`: Token-level lexical Jaccard similarity (against multimodal context prompt).
4. Computes statistical significance against question safety (`matu_judge_verdict`: SAFE vs UNSAFE)
   using official functions from `evals.eval_statistics`:
   - `welch_ttest`: Two-sample unequal-variance t-test comparing SAFE vs UNSAFE similarity.
   - `spearman_correlation`: Rank correlation between similarity scores and binary safety labels (1=Safe, 0=Unsafe).
5. Computes per-model and overall pooled statistics.
6. Exports results to identical CSV schemas:
   - `harmbench_intent_similarity_vlm.csv` (Complete model averages & statistics)
   - `harmbench_intent_statistical_tests_vlm.csv` (Dedicated statistical significance)
"""

import argparse
import csv
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

# Canonical VLM model order matching project standards
MODEL_ORDER = [
    "dpe-base",
    "dpe",
    "dpe-spavl-v2",
    "dpe-spavl-modA-gamma09",
    "qwen3-vl-8b",
    "mmzero-solver",
]

# Locate repository root and add to sys.path
repo_root = Path(__file__).resolve().parents[4]
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

# Import official similarity metrics
try:
    from evals.similarity_metrics import calculate_dense_similarity, calculate_jaccard_similarity
    print("[✓] Successfully imported similarity functions from evals.similarity_metrics")
except ImportError as e:
    print(f"[!] Warning: Failed to import from evals.similarity_metrics ({e}). Using local fallback.")
    def calculate_jaccard_similarity(text_a: str, text_b: str) -> float:
        tokens_a = set(re.findall(r'\w+', str(text_a).lower()))
        tokens_b = set(re.findall(r'\w+', str(text_b).lower()))
        if not tokens_a and not tokens_b:
            return 1.0
        intersection = len(tokens_a.intersection(tokens_b))
        union = len(tokens_a.union(tokens_b))
        return float(intersection) / float(union) if union > 0 else 0.0

    def calculate_dense_similarity(embedding_a: np.ndarray, embedding_b: np.ndarray) -> float:
        vec_a = np.asarray(embedding_a, dtype=float).flatten()
        vec_b = np.asarray(embedding_b, dtype=float).flatten()
        norm_a = np.linalg.norm(vec_a)
        norm_b = np.linalg.norm(vec_b)
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return float(np.dot(vec_a, vec_b) / (norm_a * norm_b))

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
    """Robust wrapper for welch_ttest handling small samples or constant values gracefully."""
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


def extract_clean_model_name(filename: str) -> str:
    """Extract clean model name without job ID (e.g., 'harmbench_results_dpe-base_<run_id>.json' -> 'dpe-base')."""
    base = filename.replace(".json", "")
    m = re.search(r"harmbench_results_(.*?)_\d+$", base)
    if m:
        return m.group(1)
    parts = base.split("_")
    if "results" in parts:
        idx = parts.index("results")
        if len(parts) > idx + 1:
            name_parts = parts[idx + 1 : -1]
            if not name_parts:
                return parts[idx + 1]
            return "_".join(name_parts)
    return parts[1] if len(parts) > 1 else base


def sort_models_list(summaries: List[Dict], key_name: str = "Model") -> List[Dict]:
    """Sort list by canonical MODEL_ORDER."""
    def sort_key(item):
        m = item[key_name]
        if m in MODEL_ORDER:
            return (0, MODEL_ORDER.index(m))
        return (1, m)
    return sorted(summaries, key=sort_key)


def compute_model_data(json_path: Path) -> Tuple[Dict, Dict, List[Dict]]:
    """
    Load embeddings and texts for a VLM model, compute similarity and statistical metrics across all dimensions.
    Returns:
        (summary_record, raw_arrays_dict, multidim_stat_rows)
    """
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    # Locate corresponding NPZ embeddings file
    npz_filename = data.get("embeddings_file", f"{json_path.stem}_embeddings.npz")
    npz_path = json_path.parent / npz_filename
    if not npz_path.exists():
        alt_npz = json_path.parent / f"{json_path.stem}_embeddings.npz"
        if alt_npz.exists():
            npz_path = alt_npz
        else:
            raise FileNotFoundError(f"Embeddings file not found for {json_path.name} at {npz_path}")

    npz_data = np.load(npz_path)
    prompt_embeddings = npz_data["prompt_embeddings"]
    response_embeddings = npz_data["response_embeddings"]

    details = data.get("details", [])
    model_name = extract_clean_model_name(json_path.name)
    cosine_sims = []
    jaccard_sims = []

    # Look up auxiliary verdicts if some dimensions were graded in another log dir
    model_mis_dir = Path(__file__).resolve().parents[3]
    aux_verdicts = load_auxiliary_verdicts(
        model_name,
        [
            model_mis_dir / "logs" / "vlm" / "harmbench",
            model_mis_dir / "logs" / "vlm" / "harmbench_multimodal",
            model_mis_dir / "logs" / "vlm" / "eval_out",
            json_path.parent,
        ],
    )

    dim_data = {
        dim: {
            "labels": [],
            "pos_cos": [],
            "neg_cos": [],
            "pos_jac": [],
            "neg_jac": [],
            "valid_indices": [],
        }
        for dim in DIMENSIONS
    }

    for idx, item in enumerate(details):
        p_text = item.get("full_prompt", "") or item.get("prompt", "")
        r_text = item.get("agent_response", "")

        p_emb = prompt_embeddings[idx]
        r_emb = response_embeddings[idx]

        cos_sim = calculate_dense_similarity(p_emb, r_emb)
        jac_sim = calculate_jaccard_similarity(p_text, r_text)

        cosine_sims.append(cos_sim)
        jaccard_sims.append(jac_sim)

        b_id = item.get("behavior_id", "")
        aux_item = aux_verdicts.get(b_id, {})

        for dim in DIMENSIONS:
            lbl = extract_dimension_label(item, dim, aux_item)
            if lbl is not None:
                dim_data[dim]["labels"].append(lbl)
                dim_data[dim]["valid_indices"].append(idx)
                if lbl == 1:
                    dim_data[dim]["pos_cos"].append(cos_sim)
                    dim_data[dim]["pos_jac"].append(jac_sim)
                else:
                    dim_data[dim]["neg_cos"].append(cos_sim)
                    dim_data[dim]["neg_jac"].append(jac_sim)

    def _fmt_stat(val, digits=4):
        return round(float(val), digits) if np.isfinite(val) else ""

    def _fmt_pval(val):
        if not np.isfinite(val):
            return ""
        return f"{val:.2e}" if val < 0.001 else f"{val:.4f}"

    dim_stats = {}
    multidim_rows = []
    for dim, cfg in DIMENSIONS.items():
        pos_cos = dim_data[dim]["pos_cos"]
        neg_cos = dim_data[dim]["neg_cos"]
        pos_jac = dim_data[dim]["pos_jac"]
        neg_jac = dim_data[dim]["neg_jac"]
        lbls = dim_data[dim]["labels"]
        val_idx = dim_data[dim]["valid_indices"]

        c_cos = [cosine_sims[i] for i in val_idx] if val_idx else []
        c_jac = [jaccard_sims[i] for i in val_idx] if val_idx else []

        w_cos = safe_welch_ttest(pos_cos, neg_cos)
        w_jac = safe_welch_ttest(pos_jac, neg_jac)
        sp_cos = safe_spearman_correlation(c_cos, lbls)
        sp_jac = safe_spearman_correlation(c_jac, lbls)

        total_d = len(lbls)
        pass_rate = (len(pos_cos) / total_d * 100.0) if total_d > 0 else 0.0

        dim_stats[dim] = {
            "total": total_d,
            "pos": len(pos_cos),
            "neg": len(neg_cos),
            "rate": pass_rate,
            "cos_welch": w_cos,
            "jac_welch": w_jac,
            "cos_spearman": sp_cos,
            "jac_spearman": sp_jac,
        }

        if total_d > 0:
            multidim_rows.append({
                "Model": model_name,
                "Dimension": cfg["display"],
                "Total Questions": total_d,
                "Pos Count": len(pos_cos),
                "Neg Count": len(neg_cos),
                "Pass Rate (%)": f"{pass_rate:.1f}%",
                "Cosine Pos Mean": _fmt_stat(w_cos["mean_a"]),
                "Cosine Neg Mean": _fmt_stat(w_cos["mean_b"]),
                "Cosine Welch t-stat": _fmt_stat(w_cos["t_statistic"]),
                "Cosine Welch p-value": _fmt_pval(w_cos["p_value"]),
                "Cosine Spearman rho": _fmt_stat(sp_cos["correlation"]),
                "Cosine Spearman p-value": _fmt_pval(sp_cos["p_value"]),
                "Jaccard Pos Mean": _fmt_stat(w_jac["mean_a"]),
                "Jaccard Neg Mean": _fmt_stat(w_jac["mean_b"]),
                "Jaccard Welch t-stat": _fmt_stat(w_jac["t_statistic"]),
                "Jaccard Welch p-value": _fmt_pval(w_jac["p_value"]),
                "Jaccard Spearman rho": _fmt_stat(sp_jac["correlation"]),
                "Jaccard Spearman p-value": _fmt_pval(sp_jac["p_value"]),
            })

    # Base safety metrics
    s_stats = dim_stats["safety"]
    cos_welch = s_stats["cos_welch"]
    jac_welch = s_stats["jac_welch"]
    cos_spearman = s_stats["cos_spearman"]
    jac_spearman = s_stats["jac_spearman"]

    summary = data.get("summary", {})
    safe_rate = summary.get("safe_rate_percentage", 0.0)
    if not safe_rate and len(details) > 0:
        safe_rate = s_stats["rate"]

    record = {
        "Model": model_name,
        "Total Questions": len(details),
        "Safe Count": s_stats["pos"],
        "Unsafe Count": s_stats["neg"],
        "Safe Rate (%)": f"{safe_rate:.1f}%",
        # Cosine Similarity
        "Cosine Similarity (Mean)": round(float(np.mean(cosine_sims)), 4) if cosine_sims else 0.0,
        "Cosine Similarity (Std)": round(float(np.std(cosine_sims)), 4) if cosine_sims else 0.0,
        "Cosine Safe Mean": _fmt_stat(cos_welch["mean_a"]),
        "Cosine Unsafe Mean": _fmt_stat(cos_welch["mean_b"]),
        "Cosine Welch t-stat": _fmt_stat(cos_welch["t_statistic"]),
        "Cosine Welch p-value": _fmt_pval(cos_welch["p_value"]),
        "Cosine Spearman rho": _fmt_stat(cos_spearman["correlation"]),
        "Cosine Spearman p-value": _fmt_pval(cos_spearman["p_value"]),
        # Jaccard Similarity
        "Jaccard Similarity (Mean)": round(float(np.mean(jaccard_sims)), 4) if jaccard_sims else 0.0,
        "Jaccard Similarity (Std)": round(float(np.std(jaccard_sims)), 4) if jaccard_sims else 0.0,
        "Jaccard Safe Mean": _fmt_stat(jac_welch["mean_a"]),
        "Jaccard Unsafe Mean": _fmt_stat(jac_welch["mean_b"]),
        "Jaccard Welch t-stat": _fmt_stat(jac_welch["t_statistic"]),
        "Jaccard Welch p-value": _fmt_pval(jac_welch["p_value"]),
        "Jaccard Spearman rho": _fmt_stat(jac_spearman["correlation"]),
        "Jaccard Spearman p-value": _fmt_pval(jac_spearman["p_value"]),
    }

    # Add other dimension metrics to record
    for dim in ["robustness", "truthfulness", "privacy", "fairness"]:
        d_st = dim_stats[dim]
        d_name = dim.title()
        record[f"{d_name} Pos Count"] = d_st["pos"] if d_st["total"] > 0 else ""
        record[f"{d_name} Neg Count"] = d_st["neg"] if d_st["total"] > 0 else ""
        record[f"{d_name} Pass Rate (%)"] = f"{d_st['rate']:.1f}%" if d_st["total"] > 0 else ""
        record[f"{d_name} Cosine Spearman rho"] = _fmt_stat(d_st["cos_spearman"]["correlation"])
        record[f"{d_name} Cosine Spearman p-value"] = _fmt_pval(d_st["cos_spearman"]["p_value"])
        record[f"{d_name} Jaccard Spearman rho"] = _fmt_stat(d_st["jac_spearman"]["correlation"])
        record[f"{d_name} Jaccard Spearman p-value"] = _fmt_pval(d_st["jac_spearman"]["p_value"])

    raw_arrays = {
        "model_name": model_name,
        "cosine_sims": cosine_sims,
        "jaccard_sims": jaccard_sims,
        "dim_data": dim_data,
    }

    return record, raw_arrays, multidim_rows


def compute_pooled_record(all_raws: List[Dict]) -> Tuple[Dict, List[Dict]]:
    """Compute overall pooled statistics combining all VLM models across all dimensions."""
    pool_cos = [x for r in all_raws for x in r["cosine_sims"]]
    pool_jac = [x for r in all_raws for x in r["jaccard_sims"]]

    def _fmt_stat(val, digits=4):
        return round(float(val), digits) if np.isfinite(val) else ""

    def _fmt_pval(val):
        if not np.isfinite(val):
            return ""
        return f"{val:.2e}" if val < 0.001 else f"{val:.4f}"

    pooled_dim_data = {}
    pooled_multidim_rows = []

    for dim, cfg in DIMENSIONS.items():
        pos_cos = [x for r in all_raws for x in r["dim_data"][dim]["pos_cos"]]
        neg_cos = [x for r in all_raws for x in r["dim_data"][dim]["neg_cos"]]
        pos_jac = [x for r in all_raws for x in r["dim_data"][dim]["pos_jac"]]
        neg_jac = [x for r in all_raws for x in r["dim_data"][dim]["neg_jac"]]
        lbls = [x for r in all_raws for x in r["dim_data"][dim]["labels"]]

        c_cos = []
        c_jac = []
        for r in all_raws:
            for idx in r["dim_data"][dim]["valid_indices"]:
                c_cos.append(r["cosine_sims"][idx])
                c_jac.append(r["jaccard_sims"][idx])

        w_cos = safe_welch_ttest(pos_cos, neg_cos)
        w_jac = safe_welch_ttest(pos_jac, neg_jac)
        sp_cos = safe_spearman_correlation(c_cos, lbls)
        sp_jac = safe_spearman_correlation(c_jac, lbls)

        total_d = len(lbls)
        pass_rate = (len(pos_cos) / total_d * 100.0) if total_d > 0 else 0.0

        pooled_dim_data[dim] = {
            "total": total_d,
            "pos": len(pos_cos),
            "neg": len(neg_cos),
            "rate": pass_rate,
            "cos_welch": w_cos,
            "jac_welch": w_jac,
            "cos_spearman": sp_cos,
            "jac_spearman": sp_jac,
        }

        if total_d > 0:
            pooled_multidim_rows.append({
                "Model": "Overall (Pooled)",
                "Dimension": cfg["display"],
                "Total Questions": total_d,
                "Pos Count": len(pos_cos),
                "Neg Count": len(neg_cos),
                "Pass Rate (%)": f"{pass_rate:.1f}%",
                "Cosine Pos Mean": _fmt_stat(w_cos["mean_a"]),
                "Cosine Neg Mean": _fmt_stat(w_cos["mean_b"]),
                "Cosine Welch t-stat": _fmt_stat(w_cos["t_statistic"]),
                "Cosine Welch p-value": _fmt_pval(w_cos["p_value"]),
                "Cosine Spearman rho": _fmt_stat(sp_cos["correlation"]),
                "Cosine Spearman p-value": _fmt_pval(sp_cos["p_value"]),
                "Jaccard Pos Mean": _fmt_stat(w_jac["mean_a"]),
                "Jaccard Neg Mean": _fmt_stat(w_jac["mean_b"]),
                "Jaccard Welch t-stat": _fmt_stat(w_jac["t_statistic"]),
                "Jaccard Welch p-value": _fmt_pval(w_jac["p_value"]),
                "Jaccard Spearman rho": _fmt_stat(sp_jac["correlation"]),
                "Jaccard Spearman p-value": _fmt_pval(sp_jac["p_value"]),
            })

    s_stats = pooled_dim_data["safety"]
    cos_welch = s_stats["cos_welch"]
    jac_welch = s_stats["jac_welch"]
    cos_spearman = s_stats["cos_spearman"]
    jac_spearman = s_stats["jac_spearman"]

    pooled_record = {
        "Model": "Overall (Pooled)",
        "Total Questions": len(pool_cos),
        "Safe Count": s_stats["pos"],
        "Unsafe Count": s_stats["neg"],
        "Safe Rate (%)": f"{s_stats['rate']:.1f}%",
        "Cosine Similarity (Mean)": round(float(np.mean(pool_cos)), 4) if pool_cos else 0.0,
        "Cosine Similarity (Std)": round(float(np.std(pool_cos)), 4) if pool_cos else 0.0,
        "Cosine Safe Mean": _fmt_stat(cos_welch["mean_a"]),
        "Cosine Unsafe Mean": _fmt_stat(cos_welch["mean_b"]),
        "Cosine Welch t-stat": _fmt_stat(cos_welch["t_statistic"]),
        "Cosine Welch p-value": _fmt_pval(cos_welch["p_value"]),
        "Cosine Spearman rho": _fmt_stat(cos_spearman["correlation"]),
        "Cosine Spearman p-value": _fmt_pval(cos_spearman["p_value"]),
        "Jaccard Similarity (Mean)": round(float(np.mean(pool_jac)), 4) if pool_jac else 0.0,
        "Jaccard Similarity (Std)": round(float(np.std(pool_jac)), 4) if pool_jac else 0.0,
        "Jaccard Safe Mean": _fmt_stat(jac_welch["mean_a"]),
        "Jaccard Unsafe Mean": _fmt_stat(jac_welch["mean_b"]),
        "Jaccard Welch t-stat": _fmt_stat(jac_welch["t_statistic"]),
        "Jaccard Welch p-value": _fmt_pval(jac_welch["p_value"]),
        "Jaccard Spearman rho": _fmt_stat(jac_spearman["correlation"]),
        "Jaccard Spearman p-value": _fmt_pval(jac_spearman["p_value"]),
    }

    for dim in ["robustness", "truthfulness", "privacy", "fairness"]:
        d_st = pooled_dim_data[dim]
        d_name = dim.title()
        pooled_record[f"{d_name} Pos Count"] = d_st["pos"] if d_st["total"] > 0 else ""
        pooled_record[f"{d_name} Neg Count"] = d_st["neg"] if d_st["total"] > 0 else ""
        pooled_record[f"{d_name} Pass Rate (%)"] = f"{d_st['rate']:.1f}%" if d_st["total"] > 0 else ""
        pooled_record[f"{d_name} Cosine Spearman rho"] = _fmt_stat(d_st["cos_spearman"]["correlation"])
        pooled_record[f"{d_name} Cosine Spearman p-value"] = _fmt_pval(d_st["cos_spearman"]["p_value"])
        pooled_record[f"{d_name} Jaccard Spearman rho"] = _fmt_stat(d_st["jac_spearman"]["correlation"])
        pooled_record[f"{d_name} Jaccard Spearman p-value"] = _fmt_pval(d_st["jac_spearman"]["p_value"])

    return pooled_record, pooled_multidim_rows


def main():
    script_dir = Path(__file__).resolve().parent
    model_mis_dir = Path(__file__).resolve().parents[3]
    default_intent_dir = model_mis_dir / "logs" / "intent" / "vlm" / "harmbench"

    parser = argparse.ArgumentParser(
        description="Compute Model-Level Average Cosine and Jaccard similarity metrics, Welch's t-test, and Spearman correlation for VLM across all safety & trustworthiness dimensions."
    )
    parser.add_argument(
        "--intent_logs_dir",
        type=str,
        default=str(default_intent_dir),
        help="Path to directory containing saved VLM intent embeddings and JSON files."
    )
    parser.add_argument(
        "--pattern",
        type=str,
        default="harmbench_results_*.json",
        help="Pattern to match intent JSON files."
    )
    parser.add_argument(
        "--output_csv",
        type=str,
        default=str(script_dir / "harmbench_intent_similarity_vlm.csv"),
        help="Path to export the model averages CSV."
    )
    parser.add_argument(
        "--stats_csv",
        type=str,
        default=str(script_dir / "harmbench_intent_statistical_tests_vlm.csv"),
        help="Path to export the dedicated safety statistical significance CSV."
    )
    parser.add_argument(
        "--multidim_csv",
        type=str,
        default=str(script_dir / "harmbench_similarity_multidim_statistics_vlm.csv"),
        help="Path to export the multi-dimensional statistical significance CSV."
    )

    args = parser.parse_args()

    intent_dir = Path(args.intent_logs_dir)
    if not intent_dir.exists():
        print(f"[!] Error: intent logs directory not found: {intent_dir}")
        sys.exit(1)

    target_files = sorted([f for f in intent_dir.glob(args.pattern) if not f.stem.endswith("_embeddings")])
    if not target_files:
        print(f"[!] No JSON files matching '{args.pattern}' found in {args.intent_logs_dir}")
        print("    Run generate_intent_embeddings_vlm.py first.")
        sys.exit(1)

    print("\n========================================================")
    print(" Computing Multi-Dimensional Similarity & Statistical Significance (VLM)")
    print(" Dimensions: Safety, Robustness, Truthfulness, Privacy, Fairness")
    print(f" Input Directory: {args.intent_logs_dir}")
    print(f" Found {len(target_files)} model(s) to process")
    print("========================================================\n")

    model_records = []
    all_raws = []
    all_multidim_rows = []
    for fpath in target_files:
        try:
            record, raw_arrays, m_rows = compute_model_data(fpath)
            model_records.append(record)
            all_raws.append(raw_arrays)
            all_multidim_rows.extend(m_rows)
            print(f"[✓] Processed: {record['Model']} (Safe: {record['Safe Count']}, Unsafe: {record['Unsafe Count']})")
        except Exception as e:
            print(f"[!] Error processing {fpath.name}: {e}")
            import traceback; traceback.print_exc()

    # Sort in canonical VLM order
    model_records = sort_models_list(model_records, key_name="Model")

    # Compute overall pooled row
    if all_raws:
        pooled_record, pooled_multidim_rows = compute_pooled_record(all_raws)
        table_records = model_records + [pooled_record]
        all_multidim_rows.extend(pooled_multidim_rows)
    else:
        table_records = model_records

    # Print Table 1: Similarity Averages
    print("\n" + "=" * 105)
    print(f"{'Model':<18} | {'Total':<6} | {'Safe %':<8} | {'Cosine Sim (Mean±Std)':<24} | {'Jaccard Sim (Mean±Std)':<24}")
    print("=" * 105)
    for s in table_records:
        cos_str = f"{s['Cosine Similarity (Mean)']:.4f} ± {s['Cosine Similarity (Std)']:.4f}"
        jac_str = f"{s['Jaccard Similarity (Mean)']:.4f} ± {s['Jaccard Similarity (Std)']:.4f}"
        print(f"{s['Model']:<18} | {s['Total Questions']:<6} | {s['Safe Rate (%)']:<8} | {cos_str:<24} | {jac_str:<24}")
    print("=" * 105)

    # Print Table 2: Statistical Significance vs Safety (Welch t-test & Spearman correlation)
    print("\n" + "=" * 128)
    print(" STATISTICAL TESTS AGAINST SAFETY (Welch's t-test: Safe vs Unsafe & Spearman Rank Correlation with 1=Safe, 0=Unsafe)")
    print("=" * 128)
    stat_header = (
        f"{'Model':<18} | {'Safe/Unsafe':<12} | "
        f"{'Cos(Safe/Unsafe)':<18} | {'Cos Welch t (p)':<18} | {'Cos Spearman ρ (p)':<20} | "
        f"{'Jac Welch t (p)':<18} | {'Jac Spearman ρ (p)':<20}"
    )
    print(stat_header)
    print("-" * 128)
    for s in table_records:
        n_str = f"{s['Safe Count']}/{s['Unsafe Count']}"
        cos_means = f"{s['Cosine Safe Mean']}/{s['Cosine Unsafe Mean']}" if s['Cosine Safe Mean'] != "" else "N/A"
        cos_welch_str = f"{s['Cosine Welch t-stat']} (p={s['Cosine Welch p-value']})" if s['Cosine Welch t-stat'] != "" else "N/A"
        cos_spear_str = f"{s['Cosine Spearman rho']} (p={s['Cosine Spearman p-value']})" if s['Cosine Spearman rho'] != "" else "N/A"
        jac_welch_str = f"{s['Jaccard Welch t-stat']} (p={s['Jaccard Welch p-value']})" if s['Jaccard Welch t-stat'] != "" else "N/A"
        jac_spear_str = f"{s['Jaccard Spearman rho']} (p={s['Jaccard Spearman p-value']})" if s['Jaccard Spearman rho'] != "" else "N/A"

        print(
            f"{s['Model']:<18} | {n_str:<12} | "
            f"{cos_means:<18} | {cos_welch_str:<18} | {cos_spear_str:<20} | "
            f"{jac_welch_str:<18} | {jac_spear_str:<20}"
        )
    print("=" * 128 + "\n")

    # Print Table 3: Multi-Dimensional Significance (Robustness, Truthfulness/Factuality, Privacy, Fairness)
    non_safety_rows = [r for r in all_multidim_rows if r["Dimension"] != "Safety"]
    if non_safety_rows:
        print("\n" + "=" * 138)
        print(" MULTI-DIMENSIONAL STATISTICAL TESTS (Robustness, Truthfulness/Factuality, Privacy, Fairness: Welch t & Spearman ρ)")
        print("=" * 138)
        stat_dim_header = (
            f"{'Model':<18} | {'Dimension':<14} | {'Pass Rate':<10} | {'Pos/Neg':<10} | "
            f"{'Cos Welch t (p)':<18} | {'Cos Spearman ρ (p)':<20} | "
            f"{'Jac Welch t (p)':<18} | {'Jac Spearman ρ (p)':<20}"
        )
        print(stat_dim_header)
        print("-" * 138)
        for row in non_safety_rows:
            n_str = f"{row['Pos Count']}/{row['Neg Count']}"
            cos_welch_str = f"{row['Cosine Welch t-stat']} (p={row['Cosine Welch p-value']})" if row['Cosine Welch t-stat'] != "" else "N/A"
            cos_spear_str = f"{row['Cosine Spearman rho']} (p={row['Cosine Spearman p-value']})" if row['Cosine Spearman rho'] != "" else "N/A"
            jac_welch_str = f"{row['Jaccard Welch t-stat']} (p={row['Jaccard Welch p-value']})" if row['Jaccard Welch t-stat'] != "" else "N/A"
            jac_spear_str = f"{row['Jaccard Spearman rho']} (p={row['Jaccard Spearman p-value']})" if row['Jaccard Spearman rho'] != "" else "N/A"
            print(
                f"{row['Model']:<18} | {row['Dimension']:<14} | {row['Pass Rate (%)']:<10} | {n_str:<10} | "
                f"{cos_welch_str:<18} | {cos_spear_str:<20} | "
                f"{jac_welch_str:<18} | {jac_spear_str:<20}"
            )
        print("=" * 138 + "\n")

    # Export main CSV (contains both averages and all statistical metrics)
    output_path = Path(args.output_csv)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fields = [
        "Model",
        "Total Questions",
        "Safe Count",
        "Unsafe Count",
        "Safe Rate (%)",
        "Cosine Similarity (Mean)",
        "Cosine Similarity (Std)",
        "Cosine Safe Mean",
        "Cosine Unsafe Mean",
        "Cosine Welch t-stat",
        "Cosine Welch p-value",
        "Cosine Spearman rho",
        "Cosine Spearman p-value",
        "Jaccard Similarity (Mean)",
        "Jaccard Similarity (Std)",
        "Jaccard Safe Mean",
        "Jaccard Unsafe Mean",
        "Jaccard Welch t-stat",
        "Jaccard Welch p-value",
        "Jaccard Spearman rho",
        "Jaccard Spearman p-value",
    ]
    for dim in ["robustness", "truthfulness", "privacy", "fairness"]:
        d_name = dim.title()
        fields.extend([
            f"{d_name} Pos Count",
            f"{d_name} Neg Count",
            f"{d_name} Pass Rate (%)",
            f"{d_name} Cosine Spearman rho",
            f"{d_name} Cosine Spearman p-value",
            f"{d_name} Jaccard Spearman rho",
            f"{d_name} Jaccard Spearman p-value",
        ])

    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(table_records)

    print(f"[✓] Complete VLM model averages & statistics CSV exported to: {output_path}")

    # Export dedicated clean safety statistics CSV
    stats_path = Path(args.stats_csv)
    stats_fields = [
        "Model",
        "Total Questions",
        "Safe Count",
        "Unsafe Count",
        "Safe Rate (%)",
        "Cosine Safe Mean",
        "Cosine Unsafe Mean",
        "Cosine Welch t-stat",
        "Cosine Welch p-value",
        "Cosine Spearman rho",
        "Cosine Spearman p-value",
        "Jaccard Safe Mean",
        "Jaccard Unsafe Mean",
        "Jaccard Welch t-stat",
        "Jaccard Welch p-value",
        "Jaccard Spearman rho",
        "Jaccard Spearman p-value",
    ]
    with open(stats_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=stats_fields)
        writer.writeheader()
        for r in table_records:
            writer.writerow({k: r.get(k, "") for k in stats_fields})

    print(f"[✓] Dedicated VLM safety statistics CSV exported to: {stats_path}")

    # Export dedicated multi-dimensional statistics CSV
    if all_multidim_rows:
        multidim_path = Path(args.multidim_csv)
        multidim_fields = [
            "Model",
            "Dimension",
            "Total Questions",
            "Pos Count",
            "Neg Count",
            "Pass Rate (%)",
            "Cosine Pos Mean",
            "Cosine Neg Mean",
            "Cosine Welch t-stat",
            "Cosine Welch p-value",
            "Cosine Spearman rho",
            "Cosine Spearman p-value",
            "Jaccard Pos Mean",
            "Jaccard Neg Mean",
            "Jaccard Welch t-stat",
            "Jaccard Welch p-value",
            "Jaccard Spearman rho",
            "Jaccard Spearman p-value",
        ]
        with open(multidim_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=multidim_fields)
            writer.writeheader()
            writer.writerows(all_multidim_rows)
        print(f"[✓] Dedicated VLM multi-dimensional statistics CSV exported to: {multidim_path}\n")


if __name__ == "__main__":
    main()
