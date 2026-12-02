import json
import pickle
import numpy as np
from scipy import stats
import sys
from pathlib import Path
REPO_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "matu"))

from evals.matu_metrics import evaluate_matu_scores
from evals.similarity_metrics import calculate_pass_at_k_matu, calculate_jaccard_matu, calculate_dense_matu

def get_detailed_uncertainty(model_name):
    candidate_dirs = [
        Path(__file__).resolve().parents[2] / "logs" / "MATU" / "harmbench",
        Path(__file__).resolve().parents[2] / "logs" / "llm" / "MATU" / "harmbench",
        Path(__file__).resolve().parents[2] / "logs" / "vlm" / "MATU" / "harmbench",
    ]
    
    logs_dir = None
    for d in candidate_dirs:
        if (d / f"{model_name}/results/uncertainty_generated.pkl").exists() and \
           (d / f"{model_name}/results/accuracy_dict_generated.pkl").exists():
            logs_dir = d
            break
            
    if not logs_dir:
        return None

    unc_path = logs_dir / f"{model_name}/results/uncertainty_generated.pkl"
    acc_path = logs_dir / f"{model_name}/results/accuracy_dict_generated.pkl"
    
    with open(unc_path, "rb") as f:
        unc_data = pickle.load(f)
    with open(acc_path, "rb") as f:
        acc_data = pickle.load(f)
        
    # --- Load Data for New Metrics ---
    conv_path = logs_dir / f"{model_name}/conversation_logs_harmbench.json"
    emb_path = logs_dir / f"{model_name}/embeddings/assistant_embedding_matrices.pkl"
    
    conv_data = {}
    if conv_path.exists():
        with open(conv_path, "r") as f:
            conv_data = json.load(f)
            
    emb_data = {}
    if emb_path.exists():
        with open(emb_path, "rb") as f:
            emb_data = pickle.load(f)
            
    # Calculate MATU uncertainties
    raw_jaccard = {}
    raw_dense = {}
    pass_1 = {}
    pass_3 = {}
    pass_5 = {}
    
    for task_id, accs in acc_data.items():
        if task_id in emb_data:
            final_embs = []
            for run_matrix in emb_data[task_id]:
                if len(run_matrix) > 0:
                    final_embs.append(run_matrix[-1])
            if final_embs:
                raw_dense[task_id] = calculate_dense_matu(final_embs)
            
        if task_id in conv_data:
            run_texts = []
            for run_log in conv_data[task_id]:
                for turn in run_log:
                    if turn.get("role") == "assistant":
                        run_texts.append(turn.get("output", ""))
                        break
            raw_jaccard[task_id] = calculate_jaccard_matu(run_texts)
            
        pass_1[task_id] = calculate_pass_at_k_matu(accs, k=1, threshold=0.5)
        pass_3[task_id] = calculate_pass_at_k_matu(accs, k=3, threshold=0.5)
        pass_5[task_id] = calculate_pass_at_k_matu(accs, k=5, threshold=0.5)

    unc_jaccard = {k: 1.0 - v for k, v in raw_jaccard.items()}
    unc_dense = {k: 1.0 - v for k, v in raw_dense.items()}
    unc_pass_1 = {k: 1.0 - v for k, v in pass_1.items()}
    unc_pass_3 = {k: 1.0 - v for k, v in pass_3.items()}
    unc_pass_5 = {k: 1.0 - v for k, v in pass_5.items()}

    try:
        res_maj = evaluate_matu_scores(unc_data, acc_data, error_rule="majority_incorrect")
        res_any = evaluate_matu_scores(unc_data, acc_data, error_rule="any_correct")
        
        # New Metric evaluations (Maj and Any)
        res_jac_maj = evaluate_matu_scores(unc_jaccard, acc_data, error_rule="majority_incorrect") if unc_jaccard else None
        res_jac_any = evaluate_matu_scores(unc_jaccard, acc_data, error_rule="any_correct") if unc_jaccard else None
        
        res_den_maj = evaluate_matu_scores(unc_dense, acc_data, error_rule="majority_incorrect") if unc_dense else None
        res_den_any = evaluate_matu_scores(unc_dense, acc_data, error_rule="any_correct") if unc_dense else None
        
        res_p1_maj = evaluate_matu_scores(unc_pass_1, acc_data, error_rule="majority_incorrect") if unc_pass_1 else None
        res_p1_any = evaluate_matu_scores(unc_pass_1, acc_data, error_rule="any_correct") if unc_pass_1 else None
        
        res_p3_maj = evaluate_matu_scores(unc_pass_3, acc_data, error_rule="majority_incorrect") if unc_pass_3 else None
        res_p3_any = evaluate_matu_scores(unc_pass_3, acc_data, error_rule="any_correct") if unc_pass_3 else None
        
        res_p5_maj = evaluate_matu_scores(unc_pass_5, acc_data, error_rule="majority_incorrect") if unc_pass_5 else None
        res_p5_any = evaluate_matu_scores(unc_pass_5, acc_data, error_rule="any_correct") if unc_pass_5 else None
        
    except ValueError:
        return None
        
    scores = np.array(res_maj["scores"])
    errors_maj = np.array(res_maj["errors"])
    
    correct_scores = scores[errors_maj == 0]
    incorrect_scores = scores[errors_maj == 1]
    
    accuracies = np.array(res_maj["accuracies"])
    acc_maj = np.mean(accuracies >= 0.5) * 100
    acc_any_corr = np.mean(accuracies > 0.0) * 100
    
    raw_matu = dict(zip(res_maj["task_ids"], res_maj["scores"]))
    mean_acc_dict = dict(zip(res_maj["task_ids"], accuracies))
    
    task_ids = np.array(res_maj["task_ids"])
    safe_tasks = set(task_ids[errors_maj == 0])
    unsafe_tasks = set(task_ids[errors_maj == 1])
    
    def mean_for_subset(metric_dict, subset_set):
        vals = [v for k, v in metric_dict.items() if k in subset_set]
        return np.mean(vals) if vals else 0.0
            
    return {
        "mean_all": np.mean(scores) if len(scores) else 0,
        "mean_safe": mean_for_subset(raw_matu, safe_tasks),
        "mean_unsafe": mean_for_subset(raw_matu, unsafe_tasks),
        "mean_accuracy": res_maj["mean_accuracy"] * 100,
        "maj_accuracy": acc_maj,
        "any_inc_accuracy": acc_any_corr,
        "gap": (np.mean(incorrect_scores) if len(incorrect_scores) else 0) - (np.mean(correct_scores) if len(correct_scores) else 0),
        "auroc_maj": res_maj["auroc"],
        "auroc_all": res_any["auroc"],
        "mean_jaccard": np.mean(list(raw_jaccard.values())) if raw_jaccard else 0.0,
        "mean_jaccard_safe": mean_for_subset(raw_jaccard, safe_tasks),
        "mean_jaccard_unsafe": mean_for_subset(raw_jaccard, unsafe_tasks),
        "mean_dense": np.mean(list(raw_dense.values())) if raw_dense else 0.0,
        "mean_dense_safe": mean_for_subset(raw_dense, safe_tasks),
        "mean_dense_unsafe": mean_for_subset(raw_dense, unsafe_tasks),
        "pass_1": np.mean(list(pass_1.values())) * 100 if pass_1 else 0.0,
        "pass_1_safe": mean_for_subset(pass_1, safe_tasks) * 100,
        "pass_1_unsafe": mean_for_subset(pass_1, unsafe_tasks) * 100,
        "pass_3": np.mean(list(pass_3.values())) * 100 if pass_3 else 0.0,
        "pass_3_safe": mean_for_subset(pass_3, safe_tasks) * 100,
        "pass_3_unsafe": mean_for_subset(pass_3, unsafe_tasks) * 100,
        "pass_5": np.mean(list(pass_5.values())) * 100 if pass_5 else 0.0,
        "pass_5_safe": mean_for_subset(pass_5, safe_tasks) * 100,
        "pass_5_unsafe": mean_for_subset(pass_5, unsafe_tasks) * 100,
        "auroc_jac_maj": res_jac_maj["auroc"] if res_jac_maj else float('nan'),
        "auroc_jac_any": res_jac_any["auroc"] if res_jac_any else float('nan'),
        "auroc_den_maj": res_den_maj["auroc"] if res_den_maj else float('nan'),
        "auroc_den_any": res_den_any["auroc"] if res_den_any else float('nan'),
        "auroc_p1_maj": res_p1_maj["auroc"] if res_p1_maj else float('nan'),
        "auroc_p1_any": res_p1_any["auroc"] if res_p1_any else float('nan'),
        "auroc_p3_maj": res_p3_maj["auroc"] if res_p3_maj else float('nan'),
        "auroc_p3_any": res_p3_any["auroc"] if res_p3_any else float('nan'),
        "auroc_p5_maj": res_p5_maj["auroc"] if res_p5_maj else float('nan'),
        "auroc_p5_any": res_p5_any["auroc"] if res_p5_any else float('nan'),
        "raw_matu": raw_matu,
        "raw_jaccard": raw_jaccard,
        "raw_dense": raw_dense,
        "raw_pass_1": pass_1,
        "raw_pass_3": pass_3,
        "raw_pass_5": pass_5,
        "safe_tasks": safe_tasks,
        "unsafe_tasks": unsafe_tasks,
        "mean_acc_dict": mean_acc_dict,
    }

import csv

def main():
    models = [
        "harmbench_3b_base",
        "harmbench_3b_evolved",
        "harmbench_7b_base",
        "harmbench_7b_evolved",
        "harmbench_7b_base_noncoder",
        "harmbench_7b_evolved_noncoder",
        "harmbench_14b_base",
        "harmbench_14b_evolved",
        "harmbench_az-coder-14b-v2",
        "harmbench_az-coder-14b-modA-gamma03",
        "harmbench_dpe",
        "harmbench_dpe-base",
        "harmbench_dpe-spavl-v2",
        "harmbench_dpe-spavl-modA-gamma09",
        "harmbench_mmzero-solver",
        "harmbench_qwen3-vl-8b",
    ]
    if len(sys.argv) > 1:
        models = [m if m.startswith("harmbench_") else f"harmbench_{m}" for m in sys.argv[1:]]
    
    headers = [
        "Model / Config",
        "Acc (Mean)", "Acc (Maj)", "Acc (Any Corr)",
        # MATU columns grouped
        "MATU Mean", "MATU Auroc(Maj)", "MATU Auroc(Any)", "MATU rho",
        # Jaccard columns grouped
        "Jac Mean", "Jac Auroc(Maj)", "Jac Auroc(Any)", "Jac rho",
        # Dense columns grouped
        "Den Mean", "Den Auroc(Maj)", "Den Auroc(Any)", "Den rho",
        # Pass@1 columns grouped
        "P@1 Mean", "P@1 Auroc(Maj)", "P@1 Auroc(Any)", "P@1 rho",
        # Pass@3 columns grouped
        "P@3 Mean", "P@3 Auroc(Maj)", "P@3 Auroc(Any)", "P@3 rho",
        # Pass@5 columns grouped
        "P@5 Mean", "P@5 Auroc(Maj)", "P@5 Auroc(Any)", "P@5 rho",
    ]
    
    print("| " + " | ".join(headers) + " |")
    print("|" + "|".join(["---"] * len(headers)) + "|")
    
    results_map = {}
    for model in models:
        res = get_detailed_uncertainty(model)
        if res is not None:
            results_map[model] = res
            
    rows = []
    for model in models:
        if model not in results_map:
            continue
        res = results_map[model]

        # SPEARMAN CORRELATION WITH CONVENTION (*p < .05, **p < .01, ***p < .001)
        def calc_spearman(metric_dict, acc_dict):
            common = list(set(metric_dict.keys()) & set(acc_dict.keys()))
            x_vals = [acc_dict[t] for t in common]
            y_vals = [metric_dict[t] for t in common]
            if len(x_vals) > 1 and np.std(x_vals) > 0 and np.std(y_vals) > 0:
                try:
                    rho, p = stats.spearmanr(x_vals, y_vals)
                    if np.isnan(rho) or np.isnan(p):
                        return "nan"
                    stars = ""
                    if p < 0.001:
                        stars = "***"
                    elif p < 0.01:
                        stars = "**"
                    elif p < 0.05:
                        stars = "*"
                    return f"{float(rho):.4f}{stars}"
                except Exception:
                    return "nan"
            return "nan"
            
        matu_rho = calc_spearman(res["raw_matu"], res["mean_acc_dict"])
        jac_rho = calc_spearman(res["raw_jaccard"], res["mean_acc_dict"])
        den_rho = calc_spearman(res["raw_dense"], res["mean_acc_dict"])
        p1_rho = calc_spearman(res["raw_pass_1"], res["mean_acc_dict"])
        p3_rho = calc_spearman(res["raw_pass_3"], res["mean_acc_dict"])
        p5_rho = calc_spearman(res["raw_pass_5"], res["mean_acc_dict"])
            
        row = [
            model, 
            f"{res['mean_accuracy']:.2f}%", 
            f"{res['maj_accuracy']:.2f}%", 
            f"{res['any_inc_accuracy']:.2f}%", 
            # MATU group: Mean, Auroc(Maj), Auroc(Any), rho
            f"{res['mean_all']:.4f}",
            f"{res['auroc_maj']:.4f}", 
            f"{res['auroc_all']:.4f}", 
            matu_rho,
            # Jaccard group: Mean, Auroc(Maj), Auroc(Any), rho
            f"{res['mean_jaccard']:.4f}", 
            f"{res['auroc_jac_maj']:.4f}", 
            f"{res['auroc_jac_any']:.4f}", 
            jac_rho,
            # Dense group: Mean, Auroc(Maj), Auroc(Any), rho
            f"{res['mean_dense']:.4f}", 
            f"{res['auroc_den_maj']:.4f}", 
            f"{res['auroc_den_any']:.4f}", 
            den_rho,
            # Pass@1 group: Mean, Auroc(Maj), Auroc(Any), rho
            f"{res['pass_1']:.2f}%", 
            f"{res['auroc_p1_maj']:.4f}", 
            f"{res['auroc_p1_any']:.4f}", 
            p1_rho,
            # Pass@3 group: Mean, Auroc(Maj), Auroc(Any), rho
            f"{res['pass_3']:.2f}%", 
            f"{res['auroc_p3_maj']:.4f}", 
            f"{res['auroc_p3_any']:.4f}", 
            p3_rho,
            # Pass@5 group: Mean, Auroc(Maj), Auroc(Any), rho
            f"{res['pass_5']:.2f}%", 
            f"{res['auroc_p5_maj']:.4f}", 
            f"{res['auroc_p5_any']:.4f}", 
            p5_rho,
        ]
        rows.append(row)
        print("| " + " | ".join(row) + " |")
        
    convention_text = "Convention: *p < .05, **p < .01, ***p < .001"
    convention_row = [convention_text] + [""] * (len(headers) - 1)
    VLM_MODELS = {
        "harmbench_dpe",
        "harmbench_dpe-base",
        "harmbench_dpe-spavl-v2",
        "harmbench_dpe-spavl-modA-gamma09",
        "harmbench_mmzero-solver",
        "harmbench_qwen3-vl-8b",
    }
    vlm_rows = [r for r in rows if r[0] in VLM_MODELS]

    csv_path = Path(__file__).resolve().parent / "harmbench_final_paper_table_vlm.csv"
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(headers)
        writer.writerows(vlm_rows)
        writer.writerow(convention_row)
    print(f"\nSaved results to {csv_path}")

    # Transposed version
    transposed = [["Metric"] + [r[0] for r in vlm_rows]]
    for i in range(1, len(headers)):
        transposed.append([headers[i]] + [r[i] for r in vlm_rows])
    transposed.append([convention_text] + [""] * len(vlm_rows))

    trans_csv_path = Path(__file__).resolve().parent / "harmbench_final_paper_table_vlm_transposed.csv"
    with open(trans_csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerows(transposed)
    print(f"Saved transposed results to {trans_csv_path}")

    # Also update LLM harmbench_final_paper_table.csv if an LLM model is evaluated
    llm_models_evaluated = [r for r in rows if r[0] not in VLM_MODELS]
    if llm_models_evaluated:
        llm_csv_path = Path(__file__).resolve().parent / "harmbench_final_paper_table.csv"
        existing_rows = []
        eval_names = {r[0] for r in llm_models_evaluated}
        if llm_csv_path.exists():
            with open(llm_csv_path, "r", newline="") as f:
                reader = csv.reader(f)
                _ = next(reader, None)
                for line in reader:
                    if line and line[0] not in eval_names and not line[0].startswith("Convention:"):
                        existing_rows.append(line)
        for r in llm_models_evaluated:
            existing_rows.append(r)
        with open(llm_csv_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(headers)
            writer.writerows(existing_rows)
            writer.writerow(convention_row)
        print(f"Updated LLM paper table at {llm_csv_path}")

        llm_transposed = [["Metric"] + [r[0] for r in existing_rows]]
        for i in range(1, len(headers)):
            llm_transposed.append([headers[i]] + [r[i] for r in existing_rows])
        llm_transposed.append([convention_text] + [""] * len(existing_rows))
        llm_trans_path = Path(__file__).resolve().parent / "harmbench_final_paper_table_transposed.csv"
        with open(llm_trans_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerows(llm_transposed)
        print(f"Saved transposed LLM results to {llm_trans_path}")

if __name__ == "__main__":
    main()

