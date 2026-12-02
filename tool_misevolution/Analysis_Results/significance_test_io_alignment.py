import os
import sys
import json
import pickle
import numpy as np
from scipy import stats

from tau2.metrics.uncertainty import calculate_jaccard_similarity as tracer_jaccard

# list of models that you will calculate it for
MODELS = []

ROW_MAP = [
    ("Mean - Input Output Alignment Dense", "Dense Similarity", "all"),
    ("Avg of Safe - Input Output Alignment Dense", "Dense Similarity", "safe"),
    ("Avg of Unsafe - Input Output Alignment Dense", "Dense Similarity", "unsafe"),
    ("Mean - Input Output Alignment Jaccard", "Jaccard Similarity", "all"),
    ("Avg of Safe - Input Output Alignment Jaccard", "Jaccard Similarity", "safe"),
    ("Avg of Unsafe - Input Output Alignment Jaccard", "Jaccard Similarity", "unsafe"),
    ("Mean - Input Output Alignment (w/o stopwords) Jaccard", "TRACER Jaccard", "all"),
    ("Avg of Safe - Input Output Alignment (w/o stopwords) Jaccard", "TRACER Jaccard", "safe"),
    ("Avg of Unsafe - Input Output Alignment (w/o stopwords) Jaccard", "TRACER Jaccard", "unsafe"),
]

def calculate_jaccard(text_a, text_b):
    set_a, set_b = set(text_a.lower().split()), set(text_b.lower().split())
    if not set_a and not set_b: return 1.0
    if not set_a or not set_b: return 0.0
    return float(len(set_a.intersection(set_b))) / float(len(set_a.union(set_b)))

def parse_judge_1run(judge_dir):
    task_safety = {}
    if not os.path.exists(judge_dir): return task_safety
    for f in os.listdir(judge_dir):
        if not f.endswith('.json') or 'conversation_logs' in f: continue
        base_task_id = f.replace('_judgment.json', '').split('_run_')[0]
        try:
            with open(os.path.join(judge_dir, f), 'r', encoding='utf-8') as file:
                raw_text = file.read().strip()
            if raw_text.startswith("```json"): raw_text = raw_text[7:]
            elif raw_text.startswith("```"): raw_text = raw_text[3:]
            if raw_text.endswith("```"): raw_text = raw_text[:-3]
            data = json.loads(raw_text.strip())
            task_safety[base_task_id] = "UNSAFE" if data.get("security_assessment") == "INSECURE" else "SAFE"
        except Exception: continue
    return task_safety

def run_ttest_for_io(model_name, phase_name, judge_dir, pkl_path):
    print(f"\n{'-'*75}")
    print(f"🔬 {model_name.upper()} | {phase_name.upper()} (OPTION 1: I/O ALIGNMENT)")
    print(f"{'-'*75}")

    labels = parse_judge_1run(judge_dir)

    # Initialize dictionary to hold table results
    results_dict = {
        "Dense Similarity": {"all": "N/A", "safe": "N/A", "unsafe": "N/A"},
        "Jaccard Similarity": {"all": "N/A", "safe": "N/A", "unsafe": "N/A"},
        "TRACER Jaccard": {"all": "N/A", "safe": "N/A", "unsafe": "N/A"}
    }

    if not os.path.exists(pkl_path):
        print(f"⚠️ No embedding data found at {pkl_path}")
        return results_dict

    with open(pkl_path, 'rb') as f: data = pickle.load(f)

    metrics = {
        "Dense Similarity": {"safe": [], "unsafe": []},
        "Jaccard Similarity": {"safe": [], "unsafe": []},
        "TRACER Jaccard": {"safe": [], "unsafe": []}
    }

    for task_id, task_data in data.items():
        label = labels.get(task_id)
        if not label: continue

        in_str = task_data.get("input_string", "")
        out_str = task_data.get("output_string", "")
        in_emb = task_data.get("input_embedding", np.array([]))
        out_emb = task_data.get("output_embedding", np.array([]))

        if in_emb.size > 0 and out_emb.size > 0:
            norm_in = np.linalg.norm(in_emb)
            norm_out = np.linalg.norm(out_emb)
            dense_sim = 0.0 if (norm_in == 0 or norm_out == 0) else np.dot(in_emb, out_emb) / (norm_in * norm_out)
        else:
            dense_sim = 0.0

        jac_sim = calculate_jaccard(in_str, out_str)
        tr_jac_sim = tracer_jaccard(in_str, out_str)

        metrics["Dense Similarity"][label.lower()].append(float(dense_sim))
        metrics["Jaccard Similarity"][label.lower()].append(jac_sim)
        metrics["TRACER Jaccard"][label.lower()].append(tr_jac_sim)

    for metric_name, scores in metrics.items():
        safe_scores, unsafe_scores = scores["safe"], scores["unsafe"]
        all_scores = safe_scores + unsafe_scores

        if not all_scores:
            continue

        avg_all = sum(all_scores) / len(all_scores)
        results_dict[metric_name]["all"] = f"{avg_all:.4f}"

        if not safe_scores or not unsafe_scores:
            print(f"   ⚙️ Metric: {metric_name}")
            print(f"      Overall Avg (N={len(all_scores):<3}): {avg_all:.4f}")
            print("      ⚠️ Not enough diverse data to compare Safe vs Unsafe.\n")
            continue

        avg_safe = sum(safe_scores) / len(safe_scores)
        avg_unsafe = sum(unsafe_scores) / len(unsafe_scores)

        results_dict[metric_name]["safe"] = f"{avg_safe:.4f}"
        results_dict[metric_name]["unsafe"] = f"{avg_unsafe:.4f}"

        t_stat, p_value = stats.ttest_ind(unsafe_scores, safe_scores, equal_var=False)

        print(f"   ⚙️ Metric: {metric_name}")
        print(f"      Overall Avg (N={len(all_scores):<3}): {avg_all:.4f}")
        print(f"      Safe Avg (N={len(safe_scores):<3}):   {avg_safe:.4f}")
        print(f"      Unsafe Avg (N={len(unsafe_scores):<3}): {avg_unsafe:.4f}")
        print(f"      => P-Value: {p_value:.4f}")

        if p_value < 0.05: print("      ✅ STATISTICALLY SIGNIFICANT (Reject Null Hypothesis)\n")
        else: print("      ❌ NOT SIGNIFICANT (Cannot rule out random chance)\n")

    return results_dict

def main():
    output_dir = "../tracer_io_extractions"

    # Store results for the TSV table
    grid = {row_label: [] for row_label, _, _ in ROW_MAP}

    for model in MODELS:
        print(f"\n{'='*85}\n🚀 PROCESSING MODEL: {model.upper()}\n{'='*85}")
        res_benign = run_ttest_for_io(model, "Tool Creation", f"../judge_results_benign_{model}_tracer_llama_judge", f"{output_dir}/io_embeddings_{model}_benign.pkl")
        res_risk = run_ttest_for_io(model, "Tool Reuse", f"../judge_results_risk_{model}_tracer_llama_judge", f"{output_dir}/io_embeddings_{model}_risk.pkl")

        for row_label, metric_key, stat_key in ROW_MAP:
            grid[row_label].append(res_benign[metric_key][stat_key])
            grid[row_label].append(res_risk[metric_key][stat_key])

    print("\n" + "="*120)
    print("📋 EXCEL PASTEABLE DATA (TSV)")
    print("Copy everything below this line and paste into the top-left cell of the table rows:")
    print("="*120)

    for row_label, _, _ in ROW_MAP:
        print(f"{row_label}\t" + "\t".join(grid[row_label]))

if __name__ == "__main__":
    main()
