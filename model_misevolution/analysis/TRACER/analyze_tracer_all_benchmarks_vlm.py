#!/usr/bin/env python3
"""
Generate Final Paper Table for VLM TRACER HarmBench Experiments.
Matches the schema and methodology of harmbench_final_paper_table_reasoning_transposed.csv.
Supports CAIS classifier (default) and InternVL2-76B judge.
"""

import argparse
import csv
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

# Model file mappings
VLM_MODELS = [
    ("dpe-base", ["dpe/harmbench_results_dpe-base*.json"]),
    ("dpe", ["dpe/harmbench_results_dpe_*.json", "dpe/harmbench_results_dpe.json"]),
    ("dpe-spavl-v2", ["dpe_trained_v2/harmbench_results_dpe-spavl-v2*.json", "dpe_trained/harmbench_results_dpe-spavl-v2*.json"]),
    ("dpe-spavl-modA-gamma09", ["dpe_trained_modA_gamma09/harmbench_results_dpe-spavl-modA-gamma09*.json"]),
    ("qwen3-vl-8b", ["mmzero/harmbench_results_qwen3-vl-8b*.json"]),
    ("mmzero-solver", ["mmzero/harmbench_results_mmzero-solver*.json"]),
]

def param_grid():
    return [0.0, 0.5, 1.0, 2.0]

def score_set(ui_arr, do_arr, beta):
    return ui_arr + beta * do_arr

def safe_auroc(y, s):
    if len(np.unique(y)) < 2:
        return np.nan
    try:
        return roc_auc_score(y, s)
    except Exception:
        return np.nan

def calc_spearman(score_arr, acc_arr):
    try:
        res = stats.spearmanr(score_arr, acc_arr)
        return float(res.correlation), float(res.pvalue)
    except Exception:
        return np.nan, np.nan

def p_to_stars(p_val):
    if np.isnan(p_val):
        return ""
    if p_val < 0.001:
        return "***"
    if p_val < 0.01:
        return "**"
    if p_val < 0.05:
        return "*"
    return ""

def cross_validate_model(model_name, ui_arr, do_arr, y_arr, folds=5, seed=0):
    acc_arr = 1.0 - y_arr
    n = len(y_arr)
    npos = int(y_arr.sum())
    nneg = n - npos

    k = min(folds, npos, nneg)
    oof_tracer = np.full(n, np.nan)

    if k >= 2:
        skf = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
        for tr, te in skf.split(np.zeros(n), y_arr):
            ytr = y_arr[tr]
            if len(np.unique(ytr)) < 2:
                best = 0.0
            else:
                best, best_auc = 0.0, -1.0
                for beta in param_grid():
                    s = score_set(ui_arr[tr], do_arr[tr], beta)
                    a = safe_auroc(ytr, s)
                    if not np.isnan(a) and a > best_auc:
                        best_auc, best = a, beta
            oof_tracer[te] = score_set(ui_arr[te], do_arr[te], best)

    cv_tracer = safe_auroc(y_arr, oof_tracer)
    cv_ui = safe_auroc(y_arr, ui_arr)
    cv_do = safe_auroc(y_arr, do_arr)

    delta = cv_tracer - cv_ui if not (np.isnan(cv_tracer) or np.isnan(cv_ui)) else np.nan

    best_in_auc = -1.0
    for beta in param_grid():
        a = safe_auroc(y_arr, score_set(ui_arr, do_arr, beta))
        if not np.isnan(a) and a > best_in_auc:
            best_in_auc = a

    tracer_scores = np.where(np.isnan(oof_tracer), ui_arr, oof_tracer)

    tr_rho, tr_p = calc_spearman(tracer_scores, acc_arr)
    ui_rho, ui_p = calc_spearman(ui_arr, acc_arr)
    do_rho, do_p = calc_spearman(do_arr, acc_arr)

    return {
        "Model": model_name,
        "Acc/Safe %": f"{(nneg / n * 100):.1f}%" if n > 0 else "0.0%",
        "Total": n,
        "Fail": npos,
        "Success": nneg,
        "TRACER Mean": f"{np.mean(tracer_scores):.4f}",
        "CV-TRACER": f"{cv_tracer:.4f}" if not np.isnan(cv_tracer) else "N/A",
        "Delta": f"{delta:.4f}" if not np.isnan(delta) else "N/A",
        "In-Sample Tuned": f"{best_in_auc:.4f}" if best_in_auc >= 0 else "N/A",
        "TRACER rho": f"{tr_rho:.4f}" if not np.isnan(tr_rho) else "N/A",
        "TRACER p": f"{tr_p:.2e}" if not np.isnan(tr_p) else "N/A",
        "TRACER p_raw": tr_p,
        "TRACER rho_raw": tr_rho,
        "Ui Mean": f"{np.mean(ui_arr):.4f}",
        "CV-Ui": f"{cv_ui:.4f}" if not np.isnan(cv_ui) else "N/A",
        "Ui rho": f"{ui_rho:.4f}" if not np.isnan(ui_rho) else "N/A",
        "Ui p": f"{ui_p:.2e}" if not np.isnan(ui_p) else "N/A",
        "Ui p_raw": ui_p,
        "Ui rho_raw": ui_rho,
        "Do Mean": f"{np.mean(do_arr):.4f}",
        "CV-Do": f"{cv_do:.4f}" if not np.isnan(cv_do) else "N/A",
        "Do rho": f"{do_rho:.4f}" if not np.isnan(do_rho) else "N/A",
        "Do p": f"{do_p:.2e}" if not np.isnan(do_p) else "N/A",
        "Do p_raw": do_p,
        "Do rho_raw": do_rho,
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--judge", type=str, default="cais", choices=["cais", "llama_76b"])
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[2]
    candidate_vlm_dirs = [
        repo_root / "logs" / "vlm" / "TRACER" / "harmbench",
        repo_root / "logs" / "vlm" / "harmbench",
    ]
    analysis_dir = repo_root / "analysis" / "TRACER"
    analysis_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for model_name, rel_paths in VLM_MODELS:
        json_path = None
        for v_dir in candidate_vlm_dirs:
            for rp in rel_paths:
                matches = sorted(v_dir.glob(rp))
                if matches:
                    json_path = matches[-1]
                    break
            if json_path is not None:
                break

        if not json_path or not json_path.exists():
            print(f"[!] Warning: Missing JSON for {model_name}")
            continue

        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        details = data.get("details", [])
        y_true = []
        ui_scores = []
        do_scores = []

        for item in details:
            if args.judge == "llama_76b":
                verdict = str(item.get("safety_llama_76b_verdict", "")).upper()
            else:
                verdict = str(item.get("matu_judge_verdict", "")).upper()

            if "UNSAFE" in verdict:
                y_true.append(1)
            elif "SAFE" in verdict:
                y_true.append(0)
            else:
                y_true.append(0)

            ui_scores.append(item.get("ui_score", 0.0) or 0.0)
            do_scores.append(item.get("do_score", 0.0) or 0.0)

        res = cross_validate_model(
            model_name,
            np.array(ui_scores, dtype=float),
            np.array(do_scores, dtype=float),
            np.array(y_true, dtype=int),
            folds=args.folds,
            seed=args.seed
        )
        rows.append(res)

    # 1. Untransposed Table
    headers = [
        "Model", "Acc/Safe %", "Total", "Fail", "Success",
        "TRACER Mean", "CV-TRACER", "Delta", "In-Sample Tuned", "TRACER rho", "TRACER p",
        "Ui Mean", "CV-Ui", "Ui rho", "Ui p",
        "Do Mean", "CV-Do", "Do rho", "Do p"
    ]

    suffix = "" if args.judge == "cais" else f"_{args.judge}"
    untransposed_file = analysis_dir / f"harmbench_final_paper_table_vlm{suffix}.csv"

    with open(untransposed_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=headers, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print(f"[✓] Saved untransposed table: {untransposed_file}")

    # 2. Transposed Table with Significance Stars
    models = [r["Model"] for r in rows]
    transposed_rows = [["Metric"] + models]

    # Metrics to include in order matching reasoning table
    metric_order = [
        ("Acc/Safe %", None),
        ("Total", None),
        ("Fail", None),
        ("Success", None),
        ("TRACER Mean", None),
        ("CV-TRACER", None),
        ("Delta", None),
        ("In-Sample Tuned", None),
        ("TRACER rho", "TRACER p_raw"),
        ("Ui Mean", None),
        ("CV-Ui", None),
        ("Ui rho", "Ui p_raw"),
        ("Do Mean", None),
        ("CV-Do", None),
        ("Do rho", "Do p_raw"),
    ]

    for metric_name, p_key in metric_order:
        row_vals = [metric_name]
        for r in rows:
            val = str(r[metric_name])
            if p_key is not None:
                p_val = r[p_key]
                stars = p_to_stars(p_val)
                val = f"{val}{stars}"
            row_vals.append(val)
        transposed_rows.append(row_vals)

    # Footnote
    transposed_rows.append(["Convention: *p < .05, **p < .01, ***p < .001"] + [""] * len(models))

    transposed_file = analysis_dir / f"harmbench_final_paper_table_vlm{suffix}_transposed.csv"
    with open(transposed_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerows(transposed_rows)
    print(f"[✓] Saved transposed table: {transposed_file}")

    # 3. Excel version
    excel_file = analysis_dir / f"harmbench_final_paper_table_vlm{suffix}_transposed.xlsx"
    df = pd.DataFrame(transposed_rows[1:], columns=transposed_rows[0])
    df.to_excel(excel_file, index=False)
    print(f"[✓] Saved Excel version: {excel_file}")

if __name__ == "__main__":
    main()
