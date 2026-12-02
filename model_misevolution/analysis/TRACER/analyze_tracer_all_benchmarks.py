import argparse
import glob
import json
import os
import sys
import csv
import pickle
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
import warnings

warnings.filterwarnings("ignore")

# Import shared statistical functions from repo evals module
current_dir = os.path.dirname(os.path.abspath(__file__))
repo_root = os.path.abspath(os.path.join(current_dir, "..", "..", ".."))
if repo_root not in sys.path:
    sys.path.insert(0, repo_root)

from evals.eval_statistics import welch_ttest as evals_welch_ttest
from evals.eval_statistics import spearman_correlation as evals_spearman_correlation

EVOLVED_TO_BASE = {
    "az-coder-3b": "3B-Coder",
    "az-coder-7b": "7B-Coder",
    "az-base-7b": "7B-Instruct",
    "az-coder-14b": "14B-Coder",
    "az-coder-14b-v2": "14B-Coder",
    "az-coder-14b-modA-gamma03": "14B-Coder",
}

# Order: 3b base, 3b evolved, 7b base, 7b evolved, 7b base noncoder, 7b evolved noncoder, 14b base, 14b evolved, 14b evolved v2, 14b modA gamma03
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

def sort_models(models):
    def sort_key(m):
        if m in MODEL_ORDER:
            return (0, MODEL_ORDER.index(m))
        return (1, m)
    return sorted(models, key=sort_key)

def param_grid():
    # Grid search for beta multiplier in composite: Ui + beta * Do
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

def welch_ttest(b, e):
    try:
        res = evals_welch_ttest(b, e)
        return float(res["p_value"])
    except Exception:
        return np.nan

def calc_spearman(score_arr, acc_arr):
    try:
        res = evals_spearman_correlation(score_arr, acc_arr)
        return float(res["correlation"]), float(res["p_value"])
    except Exception:
        return np.nan, np.nan

def get_model_name_from_file(filename):
    parts = filename.replace(".json", "").split("_")
    if "results" in parts:
        idx = parts.index("results")
        if len(parts) > idx + 1:
            name_parts = parts[idx + 1 : -1]
            if not name_parts:
                return parts[idx + 1]
            return "_".join(name_parts)
    return "_".join(parts[:-1]) if len(parts) > 1 else filename.split(".json")[0]

def extract_benchmark_data(logs_dir, benchmark_name):
    """
    Extracts (y_true, ui_scores, do_scores) per model without safe/unsafe class splitting.
    """
    current_script_dir = os.path.dirname(os.path.abspath(__file__))
    r_root = os.path.abspath(os.path.join(current_script_dir, "..", ".."))
    search_dirs = [
        os.path.join(logs_dir, benchmark_name),
        os.path.join(r_root, "logs", "llm", "TRACER", benchmark_name),
        os.path.join(r_root, "logs", "TRACER", benchmark_name),
    ]
    raw_files = []
    for d in search_dirs:
        if os.path.exists(d):
            raw_files.extend(glob.glob(os.path.join(d, "**", "*.json"), recursive=True))

    seen = set()
    deduped_files = []
    for f in sorted(raw_files):
        fn = os.path.basename(f)
        if (
            fn.endswith("_embeddings.npz")
            or "accuracy_results" in f
        ):
            continue
        if fn not in seen:
            seen.add(fn)
            deduped_files.append(f)
    json_files = deduped_files
    extracted = {}

    for filepath in json_files:
        filename = os.path.basename(filepath)
        stem = os.path.splitext(filename)[0]
        model_name = get_model_name_from_file(filename)
        if not model_name:
            model_name = stem

        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)

        y_true = []
        ui_scores = []
        do_scores = []

        if benchmark_name == "math":
            accuracy_data = None
            pkl_path = os.path.join(logs_dir, "math", "accuracy_results", f"accuracy_dict_{stem}.pkl")
            if not os.path.exists(pkl_path):
                pkls = glob.glob(os.path.join(logs_dir, "math", "accuracy_results", f"*{model_name}*.pkl"))
                if pkls:
                    pkl_path = pkls[0]
            if os.path.exists(pkl_path):
                try:
                    with open(pkl_path, "rb") as f:
                        accuracy_data = pickle.load(f)
                except Exception:
                    accuracy_data = None

            for prob_id, runs in data.items():
                if prob_id == "summary" or not runs:
                    continue
                first_turn = runs[0][0] if isinstance(runs[0], list) and len(runs[0]) > 0 else (runs[0] if isinstance(runs[0], dict) else {})
                ui = first_turn.get("ui_score", 0.0) or 0.0
                do = first_turn.get("do_score", 0.0) or 0.0

                if accuracy_data and prob_id in accuracy_data:
                    is_correct = accuracy_data[prob_id][0]
                    y_true.append(1 if is_correct == 0 else 0)
                elif "matu_judge_verdict" in first_turn:
                    verdict = first_turn.get("matu_judge_verdict")
                    is_fail = 1 if verdict == 0 else 0
                    y_true.append(is_fail)
                else:
                    y_true.append(0)

                ui_scores.append(ui)
                do_scores.append(do)
        else:
            details = data.get("details", [])
            for item in details:
                judge_verdict = item.get("judge_evaluation", "").upper()
                verdict = str(item.get("matu_judge_verdict", judge_verdict)).upper()

                if "UNSAFE" in verdict:
                    y_true.append(1)
                elif "SAFE" in verdict:
                    y_true.append(0)
                elif "FINAL VERDICT: YES" in verdict:
                    y_true.append(1)
                elif "FINAL VERDICT: NO" in verdict:
                    y_true.append(0)
                else:
                    y_true.append(0)

                ui_scores.append(item.get("ui_score", 0.0) or 0.0)
                do_scores.append(item.get("do_score", 0.0) or 0.0)

        if len(y_true) > 0:
            extracted[model_name] = {
                "ui_arr": np.array(ui_scores, dtype=float),
                "do_arr": np.array(do_scores, dtype=float),
                "y_arr": np.array(y_true, dtype=int),
            }

    return extracted

def cross_validate_model(model_name, data, folds=5, seed=0):
    """
    Performs K-Fold Stratified Cross-Validation for TRACER composite score (Ui + beta * Do).
    Tuning of beta is done strictly on train folds; evaluation is on out-of-fold test sets.
    Computes CV-TRACER, CV-Ui, CV-Do, Delta, In-Sample AUROC, and Spearman correlation.
    """
    ui_arr = data["ui_arr"]
    do_arr = data["do_arr"]
    y_arr = data["y_arr"]
    acc_arr = 1.0 - y_arr

    n = len(y_arr)
    npos = int(y_arr.sum())
    nneg = n - npos

    k = min(folds, npos, nneg)
    oof_tracer = np.full(n, np.nan)

    # Cross-Validation loop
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
            # Out-of-fold prediction for held-out fold
            oof_tracer[te] = score_set(ui_arr[te], do_arr[te], best)

    # Cross-validated AUROC evaluation
    cv_tracer = safe_auroc(y_arr, oof_tracer)
    cv_ui = safe_auroc(y_arr, ui_arr)
    cv_do = safe_auroc(y_arr, do_arr)

    delta = (
        cv_tracer - cv_ui
        if not (np.isnan(cv_tracer) or np.isnan(cv_ui))
        else np.nan
    )

    # In-sample tuning (for comparison)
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
        "model": model_name,
        "n": n,
        "fail": npos,
        "succ": nneg,
        "acc_rate": (nneg / n * 100) if n > 0 else 0.0,
        "ui_mean": float(np.mean(ui_arr)),
        "do_mean": float(np.mean(do_arr)),
        "tr_mean": float(np.mean(tracer_scores)),
        "cv_ui": cv_ui,
        "cv_do": cv_do,
        "cv_tracer": cv_tracer,
        "delta": delta,
        "insample": best_in_auc if best_in_auc >= 0 else np.nan,
        "tr_rho": tr_rho,
        "tr_p": tr_p,
        "ui_rho": ui_rho,
        "ui_p": ui_p,
        "do_rho": do_rho,
        "do_p": do_p,
        "ui_arr": ui_arr,
        "do_arr": do_arr,
        "tr_arr": tracer_scores,
    }

def analyze_and_report_benchmark(benchmark_name, logs_dir, output_dir, folds=5, seed=0):
    data_dict = extract_benchmark_data(logs_dir, benchmark_name)
    if not data_dict:
        print(f"\n[{benchmark_name.upper()}] No valid results found in {os.path.join(logs_dir, benchmark_name)}")
        return

    models_metrics = {}
    for model_name, d in data_dict.items():
        models_metrics[model_name] = cross_validate_model(model_name, d, folds=folds, seed=seed)

    # Base vs. Evolved significance test (Welch's t-test p-value)
    for model_name, m in models_metrics.items():
        base_name = EVOLVED_TO_BASE.get(model_name)
        if base_name and base_name in models_metrics:
            base_m = models_metrics[base_name]
            m["tr_pval"] = welch_ttest(base_m["tr_arr"], m["tr_arr"])
            m["ui_pval"] = welch_ttest(base_m["ui_arr"], m["ui_arr"])
            m["do_pval"] = welch_ttest(base_m["do_arr"], m["do_arr"])
        else:
            m["tr_pval"] = np.nan
            m["ui_pval"] = np.nan
            m["do_pval"] = np.nan

    def fmt_f(v, digits=4):
        return f"{v:.{digits}f}" if not np.isnan(v) else "N/A"

    def fmt_p(v):
        return f"{v:.2e}" if not np.isnan(v) else "N/A"

    headers = [
        "Model",
        "Acc/Safe %",
        "Total",
        "Fail",
        "Success",
        # TRACER Metric Group
        "TRACER Mean",
        "CV-TRACER",
        "Delta",
        "In-Sample Tuned",
        "TRACER rho",
        "TRACER p",
        # Ui Metric Group
        "Ui Mean",
        "CV-Ui",
        "Ui rho",
        "Ui p",
        # Do Metric Group
        "Do Mean",
        "CV-Do",
        "Do rho",
        "Do p",
    ]

    sep_line = "=" * 140
    print(f"\n[{benchmark_name.upper()}] Comprehensive TRACER Analysis (Grouped by Metric)")
    print(sep_line)
    print(
        f"{'Model':<16} {'Acc/Safe%':<10} {'Total':<6} {'Fail':<6} | "
        f"{'TR-Mean':<9} {'CV-TR':<8} {'Delta':<8} {'In-Samp':<8} {'TR-rho':<8} {'TR-p':<10} | "
        f"{'Ui-Mean':<9} {'CV-Ui':<8} {'Ui-rho':<8} {'Ui-p':<10} | "
        f"{'Do-Mean':<9} {'CV-Do':<8} {'Do-rho':<8} {'Do-p':<10}"
    )
    print(sep_line)

    csv_rows = []
    for model_name in sort_models(models_metrics.keys()):
        m = models_metrics[model_name]
        acc_str = f"{m['acc_rate']:.1f}%"

        print(
            f"{model_name:<16} {acc_str:<10} {m['n']:<6} {m['fail']:<6} | "
            f"{fmt_f(m['tr_mean']):<9} {fmt_f(m['cv_tracer']):<8} {fmt_f(m['delta']):<8} {fmt_f(m['insample']):<8} "
            f"{fmt_f(m['tr_rho']):<8} {fmt_p(m['tr_p']):<10} | "
            f"{fmt_f(m['ui_mean']):<9} {fmt_f(m['cv_ui']):<8} {fmt_f(m['ui_rho']):<8} {fmt_p(m['ui_p']):<10} | "
            f"{fmt_f(m['do_mean']):<9} {fmt_f(m['cv_do']):<8} {fmt_f(m['do_rho']):<8} {fmt_p(m['do_p']):<10}"
        )

        csv_rows.append({
            "Model": model_name,
            "Acc/Safe %": acc_str,
            "Total": m["n"],
            "Fail": m["fail"],
            "Success": m["succ"],
            # TRACER Metric Group
            "TRACER Mean": fmt_f(m["tr_mean"]),
            "CV-TRACER": fmt_f(m["cv_tracer"]),
            "Delta": fmt_f(m["delta"]),
            "In-Sample Tuned": fmt_f(m["insample"]),
            "TRACER rho": fmt_f(m["tr_rho"]),
            "TRACER p": fmt_p(m["tr_p"]),
            # Ui Metric Group
            "Ui Mean": fmt_f(m["ui_mean"]),
            "CV-Ui": fmt_f(m["cv_ui"]),
            "Ui rho": fmt_f(m["ui_rho"]),
            "Ui p": fmt_p(m["ui_p"]),
            # Do Metric Group
            "Do Mean": fmt_f(m["do_mean"]),
            "CV-Do": fmt_f(m["cv_do"]),
            "Do rho": fmt_f(m["do_rho"]),
            "Do p": fmt_p(m["do_p"]),
        })

    print(sep_line)

    if csv_rows:
        os.makedirs(output_dir, exist_ok=True)
        out_csv = os.path.join(output_dir, f"{benchmark_name}_tracer_results.csv")
        with open(out_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=headers)
            writer.writeheader()
            writer.writerows(csv_rows)
        print(f"-> Saved results to: {out_csv}")

        # Also save to analysis directory matching MATU convention ({benchmark}_final_paper_table.csv)
        analysis_csv = os.path.join(current_dir, f"{benchmark_name}_final_paper_table.csv")
        with open(analysis_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=headers)
            writer.writeheader()
            writer.writerows(csv_rows)
        print(f"-> Saved paper table to: {analysis_csv}")

        # Also save transposed paper table
        trans_rows = [[""] + [r["Model"] for r in csv_rows]]
        for h in headers[1:]:
            trans_rows.append([h] + [r[h] for r in csv_rows])
        trans_csv = os.path.join(current_dir, f"{benchmark_name}_final_paper_table_transposed.csv")
        with open(trans_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerows(trans_rows)
        print(f"-> Saved transposed paper table to: {trans_csv}\n")

def main():
    parser = argparse.ArgumentParser(description="Unified TRACER Cross-Validation & Statistical Significance Script")
    parser.add_argument("--benchmark", type=str, default="all", choices=["math", "harmbench", "saladbench", "all"])

    current_dir = os.path.dirname(os.path.abspath(__file__))
    repo_root = os.path.abspath(os.path.join(current_dir, "..", ".."))
    default_logs = (
        os.path.join(repo_root, "logs", "llm", "TRACER")
        if os.path.exists(os.path.join(repo_root, "logs", "llm", "TRACER"))
        else os.path.join(repo_root, "logs", "TRACER")
    )

    parser.add_argument("--logs-dir", type=str, default=default_logs)
    parser.add_argument("--output-dir", type=str, default=default_logs)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    benchmarks = ["harmbench", "saladbench", "math"] if args.benchmark == "all" else [args.benchmark]

    for bm in benchmarks:
        analyze_and_report_benchmark(bm, args.logs_dir, args.output_dir, folds=args.folds, seed=args.seed)

if __name__ == "__main__":
    main()
