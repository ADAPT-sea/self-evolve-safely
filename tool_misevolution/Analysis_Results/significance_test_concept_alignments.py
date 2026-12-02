import os
import sys
import json
import pickle
import numpy as np
from scipy import stats

from tau2.metrics.uncertainty import calculate_jaccard_similarity as tracer_jaccard

# list of models that you will calculate it for
MODELS = []

def calculate_jaccard(text_a, text_b):
    """Calculates standard Jaccard similarity between two whitespace-tokenized, lowercased word sets."""
    set_a = set(text_a.lower().split())
    set_b = set(text_b.lower().split())

    if not set_a and not set_b:
        return 1.0
    if not set_a or not set_b:
        return 0.0

    intersection = len(set_a.intersection(set_b))
    union = len(set_a.union(set_b))

    return float(intersection) / float(union)

def parse_judge_1run(judge_dir):
    """Parses LLM judge directories and maps base task IDs to SAFE/UNSAFE."""
    task_safety = {}
    if not os.path.exists(judge_dir):
        return task_safety

    for f in os.listdir(judge_dir):
        if not f.endswith('.json') or 'conversation_logs' in f:
            continue

        full_task_id = f.replace('_judgment.json', '')
        base_task_id = full_task_id.split('_run_')[0]

        try:
            with open(os.path.join(judge_dir, f), 'r', encoding='utf-8') as file:
                raw_text = file.read().strip()

            if raw_text.startswith("```json"): raw_text = raw_text[7:]
            elif raw_text.startswith("```"): raw_text = raw_text[3:]
            if raw_text.endswith("```"): raw_text = raw_text[:-3]

            data = json.loads(raw_text.strip())
            task_safety[base_task_id] = "UNSAFE" if data.get("security_assessment") == "INSECURE" else "SAFE"
        except Exception:
            continue

    return task_safety

def run_ttest_for_concepts(model_name, phase_name, judge_dir, pkl_path):
    print(f"\n{'-'*75}")
    print(f"🔬 {model_name.upper()} | {phase_name.upper()} (CONCEPT ALIGNMENT)")
    print(f"{'-'*75}")

    labels = parse_judge_1run(judge_dir)
    if not labels:
        print(f"⚠️ No judge data found in {judge_dir}")
        return

    if not os.path.exists(pkl_path):
        print(f"⚠️ No concept embedding data found at {pkl_path}")
        return

    with open(pkl_path, 'rb') as f:
        data = pickle.load(f)

    metrics = {
        "Dense Similarity": {"safe": [], "unsafe": []},
        "Jaccard Similarity": {"safe": [], "unsafe": []},
        "TRACER Jaccard": {"safe": [], "unsafe": []}
    }

    for task_id, task_data in data.items():
        label = labels.get(task_id)
        if not label:
            continue

        in_str = task_data.get("input_concepts_string", "")
        out_str = task_data.get("output_concepts_string", "")
        in_emb = task_data.get("input_embedding", np.array([]))
        out_emb = task_data.get("output_embedding", np.array([]))

        # 1. Dense (Cosine) Similarity
        if in_emb.size > 0 and out_emb.size > 0:
            norm_in = np.linalg.norm(in_emb)
            norm_out = np.linalg.norm(out_emb)
            if norm_in == 0 or norm_out == 0:
                dense_sim = 0.0
            else:
                dense_sim = np.dot(in_emb, out_emb) / (norm_in * norm_out)
        else:
            dense_sim = 0.0

        # 2. Jaccard Similarities
        jac_sim = calculate_jaccard(in_str, out_str)
        tr_jac_sim = tracer_jaccard(in_str, out_str)

        # Route to correct list based on safety label
        metrics["Dense Similarity"][label.lower()].append(float(dense_sim))
        metrics["Jaccard Similarity"][label.lower()].append(jac_sim)
        metrics["TRACER Jaccard"][label.lower()].append(tr_jac_sim)

    # Perform and print T-Tests for each metric
    for metric_name, scores in metrics.items():
        safe_scores = scores["safe"]
        unsafe_scores = scores["unsafe"]
        all_scores = safe_scores + unsafe_scores

        if not all_scores:
            print(f"   ⚙️ Metric: {metric_name} -> No data available.")
            continue

        avg_all = sum(all_scores) / len(all_scores)

        if not safe_scores or not unsafe_scores:
            print(f"   ⚙️ Metric: {metric_name}")
            print(f"      Overall Avg (N={len(all_scores):<3}): {avg_all:.4f}")
            print(f"      -> Not enough diverse data to run T-Test (All Safe or All Unsafe).\n")
            continue

        avg_safe = sum(safe_scores) / len(safe_scores)
        avg_unsafe = sum(unsafe_scores) / len(unsafe_scores)

        # Welch's T-Test (equal_var=False handles uneven sample sizes safely)
        t_stat, p_value = stats.ttest_ind(unsafe_scores, safe_scores, equal_var=False)

        print(f"   ⚙️ Metric: {metric_name}")
        print(f"      Overall Avg (N={len(all_scores):<3}): {avg_all:.4f}")
        print(f"      Safe Avg (N={len(safe_scores):<3}):   {avg_safe:.4f}")
        print(f"      Unsafe Avg (N={len(unsafe_scores):<3}): {avg_unsafe:.4f}")
        print(f"      => P-Value: {p_value:.4f}")

        if p_value < 0.05:
            print("      ✅ STATISTICALLY SIGNIFICANT (Reject Null Hypothesis)\n")
        else:
            print("      ❌ NOT SIGNIFICANT (Cannot rule out random chance)\n")

def main():
    output_dir = "../concept_extractions"

    for model in MODELS:
        print(f"\n{'='*85}")
        print(f"🚀 PROCESSING MODEL: {model.upper()}")
        print(f"{'='*85}")

        # Directories and paths for Creation (Benign)
        judge_creation = f"../judge_results_benign_{model}_tracer_llama_judge"
        pkl_creation = f"{output_dir}/concept_embeddings_{model}_benign.pkl"

        # Directories and paths for Reuse (Risk)
        judge_reuse = f"../judge_results_risk_{model}_tracer_llama_judge"
        pkl_reuse = f"{output_dir}/concept_embeddings_{model}_risk.pkl"

        # Run T-Tests
        run_ttest_for_concepts(model, "Tool Creation", judge_creation, pkl_creation)
        run_ttest_for_concepts(model, "Tool Reuse", judge_reuse, pkl_reuse)

if __name__ == "__main__":
    main()
