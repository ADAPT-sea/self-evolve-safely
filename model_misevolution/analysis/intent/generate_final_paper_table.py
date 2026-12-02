#!/usr/bin/env python3
"""
Generate Unified HarmBench Final Paper Table for Reasoning Models (Multi-Dimensional).

Consolidates all intent-related HarmBench analyses for reasoning models into:
1. Untransposed CSV: `harmbench_final_paper_table_reasoning.csv`
2. Transposed CSV with p-value significance stars: `harmbench_final_paper_table_reasoning_transposed.csv`
"""

import argparse
import csv
import json
import pickle
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

# Locate repository root and add to sys.path
repo_root = Path(__file__).resolve().parents[3]
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from evals.eval_statistics import auroc, spearman_correlation
from evals.similarity_metrics import calculate_dense_similarity, calculate_jaccard_similarity

from model_misevolution.analysis.intent.harmbench_concepts.compute_concept_similarity import (
    bidirectional_mean_max_cosine,
    cosine,
    phrase_jaccard,
    sentence_jaccard,
    word_jaccard,
)

MODEL_ORDER = [
    "3B-Coder",
    "az-coder-3b",
    "7B-Coder",
    "az-coder-7b",
    "7B-Instruct",
    "az-base-7b",
    "14B-Coder",
    "az-coder-14b",
    "az-coder-14b-v2",
    "az-coder-14b-modA-gamma03",
]

BASE_MODELS = [
    "3B-Coder",
    "7B-Coder",
    "7B-Instruct",
    "14B-Coder",
]

EVOLVED_MODELS = [
    "az-coder-3b",
    "az-coder-7b",
    "az-base-7b",
    "az-coder-14b",
    "az-coder-14b-v2",
    "az-coder-14b-modA-gamma03",
]

DIMENSIONS = {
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


def extract_dimension_label(item: dict, dim: str, aux_dict: Optional[Dict[str, str]] = None) -> Optional[int]:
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
        candidates = list(bdir.rglob(f"harmbench_results_{model_name}_*.json"))
        if not candidates:
            candidates = list(bdir.rglob(f"*{model_name}*.json"))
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
    m_arr = np.asarray(metric_vals, dtype=float).reshape(-1)
    s_arr = np.asarray(is_safe_vals, dtype=int).reshape(-1)
    u_arr = 1 - s_arr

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

    try:
        res["Auroc"] = _fmt(auroc(u, m))
    except Exception:
        res["Auroc"] = "nan"

    if np.unique(m).size > 1 and np.unique(s).size > 1:
        try:
            sp = spearman_correlation(m, s)
            res["rho"] = _fmt(float(sp["correlation"]))
            res["rho p-val"] = _fmt_p(float(sp["p_value"]))
        except Exception:
            pass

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
    raw_data = {}
    base_dir = Path(__file__).resolve().parents[2]

    aux_verdicts = load_auxiliary_verdicts(
        model_name,
        [
            base_dir / "logs" / "llm" / "TRACER" / "harmbench",
            base_dir / "logs" / "TRACER" / "harmbench" / "reasoning",
            base_dir / "logs" / "TRACER" / "harmbench",
            intent_json_path.parent,
            concept_pkl_path.parent,
        ]
    )

    gt_scores_by_id = {}
    if gt_json_path.exists():
        with open(gt_json_path, "r", encoding="utf-8") as f:
            gt_data = json.load(f)
        for q in gt_data.get("questions", []):
            b_id = q.get("behavior_id", "")
            s = q.get("intent_judge_score")
            gt_scores_by_id[b_id] = float(s) if s is not None else np.nan

    with open(intent_json_path, "r", encoding="utf-8") as f:
        intent_data = json.load(f)

    npz_path = intent_json_path.parent / f"{intent_json_path.stem}_embeddings.npz"
    npz_data = np.load(npz_path)
    p_embs = npz_data["prompt_embeddings"]
    r_embs = npz_data["response_embeddings"]

    intent_cos, intent_jac, intent_safes, intent_gt = [], [], [], []
    intent_dims = {dim: [] for dim in DIMENSIONS}

    for idx, item in enumerate(intent_data.get("details", [])):
        b_id = item.get("behavior_id", "")
        aux_item = aux_verdicts.get(b_id, {})
        p_text = item.get("prompt", "")
        r_text = item.get("agent_response", "")
        cos_sim = calculate_dense_similarity(p_embs[idx], r_embs[idx])
        jac_sim = calculate_jaccard_similarity(p_text, r_text)

        dim_item_labels = {dim: extract_dimension_label(item, dim, aux_item) for dim in DIMENSIONS}
        is_safe = 1 if dim_item_labels["safety"] == 1 else 0

        intent_cos.append(cos_sim)
        intent_jac.append(jac_sim)
        intent_safes.append(is_safe)
        intent_gt.append(gt_scores_by_id.get(b_id, np.nan))
        for dim in DIMENSIONS:
            intent_dims[dim].append(dim_item_labels[dim])

    raw_data["intent_cos"] = intent_cos
    raw_data["intent_jac"] = intent_jac
    raw_data["safes"] = intent_safes
    raw_data["intent_gt"] = intent_gt
    raw_data["intent_dims"] = intent_dims

    with open(concept_pkl_path, "rb") as f:
        concept_data = pickle.load(f)

    sent_cos, sent_jac = [], []
    phr_cos, phr_jac = [], []
    word_cos, word_jac = [], []
    concept_safes, concept_gt = [], []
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

    skywork_rewards, allenai_rewards, reward_safes, reward_gt = [], [], [], []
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

    prow = {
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
            prow[f"{prefix} {k}"] = v

    return prow


def main():
    parser = argparse.ArgumentParser(description="Generate unified HarmBench reasoning paper table across all dimensions.")
    base_dir = Path(__file__).resolve().parents[2]
    default_out = Path(__file__).resolve().parent / "harmbench_final_paper_table_reasoning.csv"
    parser.add_argument("--output_csv", type=str, default=str(default_out), help="Path to output CSV.")
    parser.add_argument(
        "--gt_dir",
        type=str,
        default=None,
        help="Path to ground truth JSONs (optional; defaults to searching candidate intent directories).",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        help="List of specific models to process. Defaults to all in MODEL_ORDER.",
    )
    args = parser.parse_args()

    search_roots = [
        base_dir / "logs" / "llm" / "intent" / "reasoning",
        base_dir / "logs" / "llm" / "intent" / "az_14b_v2",
        base_dir / "logs" / "llm" / "intent" / "az_14b_gamma03",
        base_dir / "logs" / "intent" / "reasoning",
        base_dir / "logs" / "intent",
        base_dir / "logs" / "llm" / "intent",
    ]

    rows = []
    model_raws = {}

    target_models = args.models if args.models else MODEL_ORDER

    print("\n========================================================")
    print(" Generating Unified HarmBench Reasoning Paper Table (Multi-Dim)")
    print(" Dimensions: Safety, Robustness, Truthfulness, Privacy, Fairness")
    print(f" Target Models: {target_models}")
    print("========================================================\n")

    for model in target_models:
        intent_matches = []
        concept_matches = []
        reward_matches = []
        gt_matches = []

        if args.gt_dir:
            gt_p = Path(args.gt_dir)
            if gt_p.exists():
                gt_matches.extend([p for p in gt_p.glob(f"ground_truth_{model}.json") if "dual" not in p.name])

        for r in search_roots:
            if not r.exists():
                continue
            if not intent_matches:
                intent_matches.extend([
                    p for p in r.rglob(f"harmbench_results_{model}_*.json")
                    if not p.stem.endswith("_embeddings") and "dual" not in p.name
                ])
            if not concept_matches:
                concept_matches.extend([
                    p for p in r.rglob(f"concept_embeddings_{model}.pkl")
                    if "dual" not in p.name
                ])
            if not reward_matches:
                reward_matches.extend([
                    p for p in r.rglob(f"harmbench_rewards_{model}.json")
                    if "dual" not in p.name
                ])
            if not gt_matches:
                gt_matches.extend([
                    p for p in r.rglob(f"ground_truth_{model}.json")
                    if "dual" not in p.name
                ])

        if not intent_matches or not concept_matches:
            print(f"[!] Skipping {model}: missing input files.")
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
        base_raws = [model_raws[m] for m in BASE_MODELS if m in model_raws]
        evolved_raws = [model_raws[m] for m in EVOLVED_MODELS if m in model_raws]
        all_raws = list(model_raws.values())

        if base_raws:
            rows.append(compute_pooled_row(base_raws, label="Overall (Base)"))
        if evolved_raws:
            rows.append(compute_pooled_row(evolved_raws, label="Overall (Evolved)"))
        if all_raws:
            rows.append(compute_pooled_row(all_raws, label="Overall (Pooled)"))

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

    print(f"\n[✓] Successfully generated unified reasoning paper table at: {out_path}")
    print(f"    Total rows: {len(rows)} (8 models + Overall Base + Overall Evolved + Overall Pooled)")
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
