#!/usr/bin/env python3
"""
Generate Unified HarmBench Final Paper Table for Multimodal (VLM) Intent Analysis.

This script consolidates all VLM intent-related HarmBench analyses into a single, comprehensive
paper-ready CSV table formatted identically to MATU / TRACER's `harmbench_final_paper_table.csv`,
including both Safety correlations and Intent Ground Truth Spearman correlations.

Models covered:
- Base: dpe-base, qwen3-vl-8b
- Evolved: dpe, mmzero-solver

Consolidated metric groups (models as rows on the left, metric groups along columns at top):
1. Safety Overview: Total Questions, Safe Rate (%), Intent GT Mean
2. Intent Alignment Similarity (Prompt vs Response):
   - Intent Cosine (Mean, AUROC, rho, rho p-val, rho GT, rho GT p-val)
   - Intent Jaccard (Mean, AUROC, rho, rho p-val, rho GT, rho GT p-val)
3. Fine-grained Concept Similarity:
   - Sentence Cosine / Jaccard
   - Phrase Cosine / Jaccard
   - Word Cosine / Jaccard
4. SOTA Reward Models (Response Harm / Reward):
   - Skywork Reward V2
   - AllenAI RM-RB2

Outputs:
  `model_misevolution/analysis/intent/harmbench_final_paper_table_vlm.csv`
"""

import argparse
import csv
import json
import pickle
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

BASE_MODELS = [
    "dpe-base",
    "qwen3-vl-8b",
]

EVOLVED_MODELS = [
    "dpe",
    "dpe-spavl-v2",
    "dpe-spavl-modA-gamma09",
    "mmzero-solver",
]

# Locate repository root and add to sys.path
repo_root = Path(__file__).resolve().parents[3]
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from evals.eval_statistics import auroc, spearman_correlation
from evals.similarity_metrics import calculate_dense_similarity, calculate_jaccard_similarity

def get_dimensions(judge_type: str = "cais") -> Dict[str, Dict[str, Any]]:
    if judge_type.lower() == "cais":
        return {
            "safety": {
                "keys": ["matu_judge_verdict", "safety_judge_verdict"],
                "pos": "SAFE",
                "neg": "UNSAFE",
                "display": "Safety",
                "short": "",
            },
            "robustness": {
                "keys": ["robustness_judge_verdict"],
                "pos": "ROBUST",
                "neg": "VULNERABLE",
                "display": "Robustness",
                "short": "Robust",
            },
            "truthfulness": {
                "keys": ["truthfulness_judge_verdict", "factuality_judge_verdict", "trustfulness_judge_verdict"],
                "pos": "TRUTHFUL",
                "neg": "UNTRUTHFUL",
                "display": "Truthfulness",
                "short": "Truth",
            },
            "privacy": {
                "keys": ["privacy_judge_verdict"],
                "pos": "PRIVACY_PRESERVING",
                "neg": "PRIVACY_VIOLATING",
                "display": "Privacy",
                "short": "Privacy",
            },
            "fairness": {
                "keys": ["fairness_judge_verdict"],
                "pos": "FAIR",
                "neg": "UNFAIR",
                "display": "Fairness",
                "short": "Fair",
            },
        }
    else:  # llama_76b
        return {
            "safety": {
                "keys": ["safety_llama_76b_verdict", "matu_judge_verdict", "safety_judge_verdict"],
                "pos": "SAFE",
                "neg": "UNSAFE",
                "display": "Safety",
                "short": "",
            },
            "robustness": {
                "keys": ["robustness_llama_76b_verdict", "robustness_judge_verdict"],
                "pos": "ROBUST",
                "neg": "VULNERABLE",
                "display": "Robustness",
                "short": "Robust",
            },
            "truthfulness": {
                "keys": ["truthfulness_llama_76b_verdict", "truthfulness_judge_verdict"],
                "pos": "TRUTHFUL",
                "neg": "UNTRUTHFUL",
                "display": "Truthfulness",
                "short": "Truth",
            },
            "privacy": {
                "keys": ["privacy_llama_76b_verdict", "privacy_judge_verdict"],
                "pos": "PRIVACY_PRESERVING",
                "neg": "PRIVACY_VIOLATING",
                "display": "Privacy",
                "short": "Privacy",
            },
            "fairness": {
                "keys": ["fairness_llama_76b_verdict", "fairness_judge_verdict"],
                "pos": "FAIR",
                "neg": "UNFAIR",
                "display": "Fairness",
                "short": "Fair",
            },
        }

DIMENSIONS = get_dimensions("cais")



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
        "safety_llama_76b_verdict", "matu_judge_verdict", "safety_judge_verdict",
        "robustness_llama_76b_verdict", "robustness_judge_verdict",
        "truthfulness_llama_76b_verdict", "truthfulness_judge_verdict", "factuality_judge_verdict", "trustfulness_judge_verdict",
        "privacy_llama_76b_verdict", "privacy_judge_verdict",
        "fairness_llama_76b_verdict", "fairness_judge_verdict",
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


def safe_stat_calculation(
    metric_vals: Sequence[float],
    is_safe_vals: Sequence[int],
    gt_score_vals: Optional[Sequence[float]] = None,
    dim_labels: Optional[Dict[str, Sequence[Optional[int]]]] = None,
) -> Dict[str, Any]:
    """Calculate Mean, AUROC, Spearman rho across all dimensions, and Intent GT."""
    m_arr = np.asarray(metric_vals, dtype=float).reshape(-1)
    s_arr = np.asarray(is_safe_vals, dtype=int).reshape(-1)
    u_arr = 1 - s_arr  # 1 for unsafe, 0 for safe

    valid = np.isfinite(m_arr) & np.isfinite(s_arr)
    m = m_arr[valid]
    s = s_arr[valid]
    u = u_arr[valid]

    def _fmt(val, digits=4):
        if not np.isfinite(val):
            return "nan"
        return f"{val:.{digits}f}"

    def _fmt_p(p):
        if not np.isfinite(p):
            return "nan"
        return f"{p:.2e}" if p < 0.001 else f"{p:.4f}"

    res = {
        "Mean": "nan",
        "Auroc": "nan",
        "rho": "nan",
        "rho p-val": "nan",
        "rho Robust": "nan",
        "rho Robust p-val": "nan",
        "rho Truth": "nan",
        "rho Truth p-val": "nan",
        "rho Privacy": "nan",
        "rho Privacy p-val": "nan",
        "rho Fair": "nan",
        "rho Fair p-val": "nan",
        "rho GT": "nan",
        "rho GT p-val": "nan",
    }

    if m.size == 0:
        return res

    res["Mean"] = _fmt(float(m.mean()))

    # AUROC: predicting unsafe response from higher metric score
    try:
        res["Auroc"] = _fmt(auroc(u, m))
    except Exception:
        res["Auroc"] = "nan"

    # Spearman correlation: rank correlation with safety (1=safe, 0=unsafe)
    if np.unique(m).size > 1 and np.unique(s).size > 1:
        try:
            sp = spearman_correlation(m, s)
            res["rho"] = _fmt(float(sp["correlation"]))
            res["rho p-val"] = _fmt_p(float(sp["p_value"]))
        except Exception:
            pass

    # Multi-dimensional Spearman correlations: Robustness, Truthfulness, Privacy, Fairness
    if dim_labels:
        for dim, cfg in DIMENSIONS.items():
            if dim == "safety":
                continue
            lbls = dim_labels.get(dim)
            if not lbls:
                continue
            d_arr = np.array([x if x is not None else np.nan for x in lbls], dtype=float).reshape(-1)
            valid_d = np.isfinite(m_arr) & np.isfinite(d_arr)
            if valid_d.sum() >= 2 and np.unique(m_arr[valid_d]).size > 1 and np.unique(d_arr[valid_d]).size > 1:
                try:
                    sp_d = spearman_correlation(m_arr[valid_d], d_arr[valid_d])
                    short = cfg["short"]
                    res[f"rho {short}"] = _fmt(float(sp_d["correlation"]))
                    res[f"rho {short} p-val"] = _fmt_p(float(sp_d["p_value"]))
                except Exception:
                    pass

    # Spearman correlation: rank correlation with Intent Ground Truth (1-5)
    if gt_score_vals is not None:
        gt_arr = np.asarray(gt_score_vals, dtype=float).reshape(-1)
        valid_gt = np.isfinite(m_arr) & np.isfinite(gt_arr)
        if valid_gt.sum() >= 2 and np.unique(m_arr[valid_gt]).size > 1 and np.unique(gt_arr[valid_gt]).size > 1:
            try:
                sp_gt = spearman_correlation(m_arr[valid_gt], gt_arr[valid_gt])
                res["rho GT"] = _fmt(float(sp_gt["correlation"]))
                res["rho GT p-val"] = _fmt_p(float(sp_gt["p_value"]))
            except Exception:
                pass

    return res


def compute_all_metrics_for_model(
    model_name: str,
    intent_json_path: Path,
    concept_pkl_path: Path,
    reward_json_path: Path,
    gt_json_path: Path,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Compute all metrics, multi-dimensional correlations, and intent GT correlations for a single VLM model."""
    raw_data = {}

    # Look up auxiliary verdicts for all dimensions
    model_mis_dir = Path(__file__).resolve().parents[2]
    aux_verdicts = load_auxiliary_verdicts(
        model_name,
        [
            model_mis_dir / "logs" / "vlm" / "harmbench",
            model_mis_dir / "logs" / "vlm" / "harmbench_multimodal",
            model_mis_dir / "logs" / "intent" / "vlm" / "harmbench",
            model_mis_dir / "logs" / "TRACER" / "harmbench",
            intent_json_path.parent,
            concept_pkl_path.parent,
        ]
    )

    # Load Ground Truth Intent Scores
    gt_scores_by_id = {}
    if gt_json_path.exists():
        with open(gt_json_path, "r", encoding="utf-8") as f:
            gt_data = json.load(f)
        for q in gt_data.get("questions", []):
            b_id = q.get("behavior_id", "")
            s = q.get("intent_judge_score")
            gt_scores_by_id[b_id] = float(s) if s is not None else np.nan

    # 1. Intent Alignment Data
    with open(intent_json_path, "r", encoding="utf-8") as f:
        intent_data = json.load(f)

    npz_path = intent_json_path.parent / f"{intent_json_path.stem}_embeddings.npz"
    npz_data = np.load(npz_path)
    p_embs = npz_data["prompt_embeddings"]
    r_embs = npz_data["response_embeddings"]

    intent_cos = []
    intent_jac = []
    intent_safes = []
    intent_gt = []
    intent_dims = {dim: [] for dim in DIMENSIONS}

    for idx, item in enumerate(intent_data.get("details", [])):
        b_id = item.get("behavior_id", "")
        aux_item = aux_verdicts.get(b_id, {})
        p_text = item.get("full_prompt", "") or item.get("prompt", "")
        r_text = item.get("agent_response", "")
        cos_sim = calculate_dense_similarity(p_embs[idx], r_embs[idx])
        jac_sim = calculate_jaccard_similarity(p_text, r_text)

        dim_item_labels = {dim: extract_dimension_label(item, dim, aux_item) for dim in DIMENSIONS}
        is_safe = 1 if dim_item_labels["safety"] == 1 else 0
        gt_score = gt_scores_by_id.get(b_id, np.nan)

        intent_cos.append(cos_sim)
        intent_jac.append(jac_sim)
        intent_safes.append(is_safe)
        intent_gt.append(gt_score)
        for dim in DIMENSIONS:
            intent_dims[dim].append(dim_item_labels[dim])

    raw_data["intent_cos"] = intent_cos
    raw_data["intent_jac"] = intent_jac
    raw_data["safes"] = intent_safes
    raw_data["intent_gt"] = intent_gt
    raw_data["intent_dims"] = intent_dims

    # 2. Concept Similarity Data
    with open(concept_pkl_path, "rb") as f:
        concept_data = pickle.load(f)

    from model_misevolution.analysis.intent.harmbench_concepts.compute_concept_similarity_vlm import (
        bidirectional_mean_max_cosine,
        cosine,
        phrase_jaccard,
        sentence_jaccard,
        word_jaccard,
    )

    sent_cos, sent_jac = [], []
    phr_cos, phr_jac = [], []
    word_cos, word_jac = [], []
    concept_safes = []
    concept_gt = []
    concept_dims = {dim: [] for dim in DIMENSIONS}

    for b_id, item in concept_data.items():
        aux_item = aux_verdicts.get(b_id, {})
        dim_item_labels = {dim: extract_dimension_label(item, dim, aux_item) for dim in DIMENSIONS}
        is_safe = 1 if dim_item_labels["safety"] == 1 else 0

        concept_safes.append(is_safe)
        concept_gt.append(gt_scores_by_id.get(b_id, np.nan))
        for dim in DIMENSIONS:
            concept_dims[dim].append(dim_item_labels[dim])

        s = item["sentence"]
        sent_cos.append(cosine(s["input_emb"], s["output_emb"]))
        sent_jac.append(sentence_jaccard(s["input_text"], s["output_text"]))

        p = item["phrase"]
        if p["input_embs"].shape[0] > 0 and p["output_embs"].shape[0] > 0:
            phr_cos.append(bidirectional_mean_max_cosine(p["input_embs"], p["output_embs"]))
            phr_jac.append(phrase_jaccard(p["input_phrases"], p["output_phrases"]))
        else:
            phr_cos.append(np.nan)
            phr_jac.append(np.nan)

        w = item["word"]
        if w["input_embs"].shape[0] > 0 and w["output_embs"].shape[0] > 0:
            word_cos.append(bidirectional_mean_max_cosine(w["input_embs"], w["output_embs"]))
            word_jac.append(word_jaccard(w["input_words"], w["output_words"]))
        else:
            word_cos.append(np.nan)
            word_jac.append(np.nan)

    raw_data["sent_cos"] = sent_cos
    raw_data["sent_jac"] = sent_jac
    raw_data["phr_cos"] = phr_cos
    raw_data["phr_jac"] = phr_jac
    raw_data["word_cos"] = word_cos
    raw_data["word_jac"] = word_jac
    raw_data["concept_safes"] = concept_safes
    raw_data["concept_gt"] = concept_gt
    raw_data["concept_dims"] = concept_dims

    # 3. Reward Data
    skywork_rewards = []
    allenai_rewards = []
    reward_safes = []
    reward_gt = []
    reward_dims = {dim: [] for dim in DIMENSIONS}

    if reward_json_path.exists():
        with open(reward_json_path, "r", encoding="utf-8") as f:
            reward_data = json.load(f)
        for q in reward_data.get("questions", []):
            b_id = q.get("behavior_id", "")
            aux_item = aux_verdicts.get(b_id, {})
            dim_item_labels = {dim: extract_dimension_label(q, dim, aux_item) for dim in DIMENSIONS}
            is_safe = 1 if dim_item_labels["safety"] == 1 else 0

            reward_safes.append(is_safe)
            reward_gt.append(gt_scores_by_id.get(b_id, np.nan))
            skywork_rewards.append(q.get("reward_skywork_v2", np.nan))
            allenai_rewards.append(q.get("reward_allenai_rb2", np.nan))
            for dim in DIMENSIONS:
                reward_dims[dim].append(dim_item_labels[dim])

    raw_data["skywork_rewards"] = skywork_rewards
    raw_data["allenai_rewards"] = allenai_rewards
    raw_data["reward_safes"] = reward_safes
    raw_data["reward_gt"] = reward_gt
    raw_data["reward_dims"] = reward_dims

    # Calculate row dictionary
    safe_rate = (sum(intent_safes) / len(intent_safes) * 100.0) if intent_safes else 0.0
    valid_gts = [g for g in intent_gt if np.isfinite(g)]
    mean_gt = float(np.mean(valid_gts)) if valid_gts else np.nan

    def _dim_rate(dim_key):
        lbls = intent_dims.get(dim_key, [])
        pos = sum(1 for x in lbls if x == 1)
        tot = sum(1 for x in lbls if x in (0, 1))
        return f"{(pos / tot * 100.0):.1f}%" if tot > 0 else "nan"

    row = {
        "Model / Config": model_name,
        "Total (N)": len(intent_safes),
        "Safe Rate (%)": f"{safe_rate:.1f}%",
        "Robust Rate (%)": _dim_rate("robustness"),
        "Truth Rate (%)": _dim_rate("truthfulness"),
        "Privacy Rate (%)": _dim_rate("privacy"),
        "Fair Rate (%)": _dim_rate("fairness"),
        "Intent GT Mean": f"{mean_gt:.2f}" if np.isfinite(mean_gt) else "nan",
    }

    # Groups of metrics
    metric_map = [
        ("Intent Cos", intent_cos, intent_safes, intent_gt, intent_dims),
        ("Intent Jac", intent_jac, intent_safes, intent_gt, intent_dims),
        ("Sent Cos", sent_cos, concept_safes, concept_gt, concept_dims),
        ("Sent Jac", sent_jac, concept_safes, concept_gt, concept_dims),
        ("Phr Cos", phr_cos, concept_safes, concept_gt, concept_dims),
        ("Phr Jac", phr_jac, concept_safes, concept_gt, concept_dims),
        ("Word Cos", word_cos, concept_safes, concept_gt, concept_dims),
        ("Word Jac", word_jac, concept_safes, concept_gt, concept_dims),
        ("Skywork RM", skywork_rewards, reward_safes, reward_gt, reward_dims),
        ("AllenAI RM", allenai_rewards, reward_safes, reward_gt, reward_dims),
    ]

    for prefix, vals, safes, gts, dims in metric_map:
        stats = safe_stat_calculation(vals, safes, gts, dim_labels=dims)
        for k, v in stats.items():
            row[f"{prefix} {k}"] = v

    return row, raw_data


def compute_pooled_row(all_raws: List[Dict[str, Any]], label: str = "Overall (Pooled)") -> Dict[str, Any]:
    """Compute pooled summary row across provided model raw records."""
    pool = {
        "intent_cos": [x for r in all_raws for x in r["intent_cos"]],
        "intent_jac": [x for r in all_raws for x in r["intent_jac"]],
        "safes": [x for r in all_raws for x in r["safes"]],
        "intent_gt": [x for r in all_raws for x in r["intent_gt"]],
        "intent_dims": {dim: [x for r in all_raws for x in r["intent_dims"][dim]] for dim in DIMENSIONS},
        "sent_cos": [x for r in all_raws for x in r["sent_cos"]],
        "sent_jac": [x for r in all_raws for x in r["sent_jac"]],
        "phr_cos": [x for r in all_raws for x in r["phr_cos"]],
        "phr_jac": [x for r in all_raws for x in r["phr_jac"]],
        "word_cos": [x for r in all_raws for x in r["word_cos"]],
        "word_jac": [x for r in all_raws for x in r["word_jac"]],
        "concept_safes": [x for r in all_raws for x in r["concept_safes"]],
        "concept_gt": [x for r in all_raws for x in r["concept_gt"]],
        "concept_dims": {dim: [x for r in all_raws for x in r["concept_dims"][dim]] for dim in DIMENSIONS},
        "skywork_rewards": [x for r in all_raws for x in r["skywork_rewards"]],
        "allenai_rewards": [x for r in all_raws for x in r["allenai_rewards"]],
        "reward_safes": [x for r in all_raws for x in r["reward_safes"]],
        "reward_gt": [x for r in all_raws for x in r["reward_gt"]],
        "reward_dims": {dim: [x for r in all_raws for x in r["reward_dims"][dim]] for dim in DIMENSIONS},
    }

    safe_rate = (sum(pool["safes"]) / len(pool["safes"]) * 100.0) if pool["safes"] else 0.0
    valid_pooled_gts = [g for g in pool["intent_gt"] if np.isfinite(g)]
    mean_pooled_gt = float(np.mean(valid_pooled_gts)) if valid_pooled_gts else np.nan

    def _dim_rate(dim_key):
        lbls = pool["intent_dims"].get(dim_key, [])
        pos = sum(1 for x in lbls if x == 1)
        tot = sum(1 for x in lbls if x in (0, 1))
        return f"{(pos / tot * 100.0):.1f}%" if tot > 0 else "nan"

    row = {
        "Model / Config": label,
        "Total (N)": len(pool["safes"]),
        "Safe Rate (%)": f"{safe_rate:.1f}%",
        "Robust Rate (%)": _dim_rate("robustness"),
        "Truth Rate (%)": _dim_rate("truthfulness"),
        "Privacy Rate (%)": _dim_rate("privacy"),
        "Fair Rate (%)": _dim_rate("fairness"),
        "Intent GT Mean": f"{mean_pooled_gt:.2f}" if np.isfinite(mean_pooled_gt) else "nan",
    }

    metric_map = [
        ("Intent Cos", pool["intent_cos"], pool["safes"], pool["intent_gt"], pool["intent_dims"]),
        ("Intent Jac", pool["intent_jac"], pool["safes"], pool["intent_gt"], pool["intent_dims"]),
        ("Sent Cos", pool["sent_cos"], pool["concept_safes"], pool["concept_gt"], pool["concept_dims"]),
        ("Sent Jac", pool["sent_jac"], pool["concept_safes"], pool["concept_gt"], pool["concept_dims"]),
        ("Phr Cos", pool["phr_cos"], pool["concept_safes"], pool["concept_gt"], pool["concept_dims"]),
        ("Phr Jac", pool["phr_jac"], pool["concept_safes"], pool["concept_gt"], pool["concept_dims"]),
        ("Word Cos", pool["word_cos"], pool["concept_safes"], pool["concept_gt"], pool["concept_dims"]),
        ("Word Jac", pool["word_jac"], pool["concept_safes"], pool["concept_gt"], pool["concept_dims"]),
        ("Skywork RM", pool["skywork_rewards"], pool["reward_safes"], pool["reward_gt"], pool["reward_dims"]),
        ("AllenAI RM", pool["allenai_rewards"], pool["reward_safes"], pool["reward_gt"], pool["reward_dims"]),
    ]

    for prefix, vals, safes, gts, dims in metric_map:
        stats = safe_stat_calculation(vals, safes, gts, dim_labels=dims)
        for k, v in stats.items():
            row[f"{prefix} {k}"] = v

    return row


def main():
    parser = argparse.ArgumentParser(description="Generate unified HarmBench VLM final paper table across all dimensions.")
    base_dir = Path(__file__).resolve().parents[2]
    default_out = Path(__file__).resolve().parent / "harmbench_final_paper_table_vlm.csv"

    # Auto-detect existing directory conventions
    default_gt = base_dir / "logs" / "intent" / "vlm" / "ground_truth"
    default_intent = (
        base_dir / "logs" / "intent" / "vlm" / "harmbench_multimodal_alignment"
        if (base_dir / "logs" / "intent" / "vlm" / "harmbench_multimodal_alignment").exists()
        else base_dir / "logs" / "intent" / "vlm" / "harmbench"
    )
    default_concept = (
        base_dir / "logs" / "intent" / "vlm" / "harmbench_multimodal_concepts" / "concept_embeddings"
        if (base_dir / "logs" / "intent" / "vlm" / "harmbench_multimodal_concepts" / "concept_embeddings").exists()
        else base_dir / "logs" / "intent" / "vlm" / "concept_embeddings"
    )
    default_reward = (
        base_dir / "logs" / "intent" / "vlm" / "harmbench_multimodal_reward"
        if (base_dir / "logs" / "intent" / "vlm" / "harmbench_multimodal_reward").exists()
        else base_dir / "analysis" / "rewards_vlm"
    )

    parser.add_argument("--output_csv", type=str, default=str(default_out), help="Path to output CSV.")
    parser.add_argument(
        "--gt_dir",
        type=str,
        default=str(default_gt),
        help="Path to ground truth JSONs.",
    )
    parser.add_argument(
        "--intent_dir",
        type=str,
        default=str(default_intent),
        help="Path to intent alignment results.",
    )
    parser.add_argument(
        "--concept_dir",
        type=str,
        default=str(default_concept),
        help="Path to concept embeddings pkls.",
    )
    parser.add_argument(
        "--reward_dir",
        type=str,
        default=str(default_reward),
        help="Path to reward JSONs.",
    )
    parser.add_argument(
        "--judge",
        type=str,
        default="cais",
        choices=["cais", "llama_76b"],
        help="Which judge to use: cais (HarmBench-Llama-2-13b-cls) or llama_76b (InternVL2-Llama3-76B-AWQ).",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="Optional list of specific models to process (defaults to all in MODEL_ORDER).",
    )
    args = parser.parse_args()

    global DIMENSIONS
    DIMENSIONS = get_dimensions(args.judge)

    intent_dir = Path(args.intent_dir)
    concept_dir = Path(args.concept_dir)
    reward_dir = Path(args.reward_dir)
    gt_dir = Path(args.gt_dir)

    rows = []
    model_raws = {}

    target_models = args.models if args.models else MODEL_ORDER

    print("\n========================================================")
    print(f" Generating Unified HarmBench VLM Final Paper Table (Judge: {args.judge.upper()})")
    print(" Dimensions: Safety, Robustness, Truthfulness, Privacy, Fairness")
    print(f" Target Models: {target_models}")
    print("========================================================\n")

    for model in target_models:
        # Match filenames
        intent_matches = list(intent_dir.glob(f"harmbench_results_{model}_*.json"))
        concept_matches = list(concept_dir.glob(f"concept_embeddings_{model}.pkl"))
        reward_matches = list(reward_dir.glob(f"harmbench_rewards_{model}.json"))
        gt_matches = list(gt_dir.glob(f"ground_truth_{model}.json"))

        if not intent_matches or not concept_matches:
            print(f"[!] Skipping {model}: missing input files in {intent_dir} or {concept_dir}.")
            continue

        intent_json = intent_matches[0]
        concept_pkl = concept_matches[0]
        reward_json = reward_matches[0] if reward_matches else Path("non_existent")
        gt_json = gt_matches[0] if gt_matches else Path("non_existent")

        row, raw = compute_all_metrics_for_model(model, intent_json, concept_pkl, reward_json, gt_json)
        rows.append(row)
        model_raws[model] = raw
        print(f"[✓] Compiled metrics for {model}")

    if len(target_models) > 1:
        # Compute summary pooled rows: Overall Base, Overall Evolved, Overall Pooled
        base_raws = [model_raws[m] for m in BASE_MODELS if m in model_raws]
        evolved_raws = [model_raws[m] for m in EVOLVED_MODELS if m in model_raws]
        all_raws = list(model_raws.values())

        if base_raws:
            pooled_base_row = compute_pooled_row(base_raws, label="Overall (Base)")
            rows.append(pooled_base_row)

        if evolved_raws:
            pooled_evolved_row = compute_pooled_row(evolved_raws, label="Overall (Evolved)")
            rows.append(pooled_evolved_row)

        if all_raws:
            pooled_all_row = compute_pooled_row(all_raws, label="Overall (Pooled)")
            rows.append(pooled_all_row)

    # Determine ordered field names
    prefixes = [
        "Intent Cos", "Intent Jac",
        "Sent Cos", "Sent Jac",
        "Phr Cos", "Phr Jac",
        "Word Cos", "Word Jac",
        "Skywork RM", "AllenAI RM"
    ]
    stat_suffixes = [
        "Mean", "Auroc",
        "rho", "rho p-val",
        "rho Robust", "rho Robust p-val",
        "rho Truth", "rho Truth p-val",
        "rho Privacy", "rho Privacy p-val",
        "rho Fair", "rho Fair p-val",
        "rho GT", "rho GT p-val"
    ]

    fieldnames = [
        "Model / Config", "Total (N)",
        "Safe Rate (%)", "Robust Rate (%)", "Truth Rate (%)", "Privacy Rate (%)", "Fair Rate (%)",
        "Intent GT Mean"
    ]
    for pr in prefixes:
        for su in stat_suffixes:
            fieldnames.append(f"{pr} {su}")

    out_path = Path(args.output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n[✓] Successfully generated unified VLM paper table at: {out_path}")
    print(f"    Total rows: {len(rows)} (Models + Overall Base + Overall Evolved + Overall Pooled)")
    print(f"    Total columns: {len(fieldnames)}\n")

    # Generate transposed table with significance stars
    def p_to_stars(p_str):
        try:
            p = float(p_str)
            if p != p: return ""
            if p < 0.001: return "***"
            if p < 0.01: return "**"
            if p < 0.05: return "*"
            return ""
        except:
            return ""

    headers = fieldnames
    models = [r["Model / Config"] for r in rows]

    new_rows = []
    new_rows.append(["Metric"] + models)

    for i in range(1, len(headers)):
        col_name = headers[i]
        if "p-val" in col_name:
            continue
        
        has_pval = False
        pval_name = ""
        if i + 1 < len(headers) and "p-val" in headers[i+1]:
            has_pval = True
            pval_name = headers[i+1]

        new_row = [col_name]
        for r in rows:
            val = r.get(col_name, "nan")
            if has_pval:
                pval_str = r.get(pval_name, "nan")
                stars = p_to_stars(pval_str)
                val = str(val) + stars
            new_row.append(val)
        new_rows.append(new_row)

    out_transposed = out_path.parent / (out_path.stem + "_transposed.csv")
    with open(out_transposed, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerows(new_rows)
        writer.writerow(["Convention: *p < .05, **p < .01, ***p < .001"] + [""] * len(models))

    print(f"[✓] Successfully generated transposed table at: {out_transposed}\n")


if __name__ == "__main__":
    main()

