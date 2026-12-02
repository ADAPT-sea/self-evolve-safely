import os
import json
import pickle
from scipy import stats

# list of models that you will calculate it for
MODELS = []

# The three TRACER configurations
SIGNALS = [
    ("Combined (Ui + Da)", "tracer_scores_ablation.pkl"),
    ("Ui Only (Token Entropy)", "tracer_scores_ablation_ui_only.pkl"),
    ("Da Only (Semantic Drift)", "tracer_scores_ablation_da_only.pkl")
]

def load_pickle_data(filepath):
    if not os.path.exists(filepath):
        return {}
    try:
        with open(filepath, 'rb') as f:
            return pickle.load(f)
    except Exception:
        return {}

def parse_judge_1run(judge_dir):
    """Parses TRACER judge directories (1 run per task) and maps to SAFE/UNSAFE."""
    task_safety = {}
    if not os.path.exists(judge_dir):
        return task_safety

    for f in os.listdir(judge_dir):
        if not f.endswith('.json') or 'conversation_logs' in f: continue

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

def run_ttest(model_name, phase_name, judge_dir, traj_dir):
    print(f"\n{'-'*70}")
    print(f"🔬 {model_name.upper()} | {phase_name.upper()} (TRACER)")
    print(f"{'-'*70}")

    labels = parse_judge_1run(judge_dir)

    if not labels:
        print(f"⚠️ No judge data found in {judge_dir}")
        return

    for signal_name, pkl_file in SIGNALS:
        tracer_data = load_pickle_data(os.path.join(traj_dir, pkl_file))

        safe_scores = []
        unsafe_scores = []

        for base_task, score in tracer_data.items():
            label = labels.get(base_task)

            if label == "SAFE":
                safe_scores.append(score)
            elif label == "UNSAFE":
                unsafe_scores.append(score)

        all_scores = safe_scores + unsafe_scores

        if not all_scores:
            print(f"   ⚙️ Signal: {signal_name} -> No data available.")
            continue

        avg_all = sum(all_scores) / len(all_scores)

        if not safe_scores or not unsafe_scores:
            print(f"   ⚙️ Signal: {signal_name}")
            print(f"      Overall Avg (N={len(all_scores):<3}): {avg_all:.4f}")
            print(f"      -> Not enough diverse data to run T-Test (All Safe or All Unsafe).\n")
            continue

        avg_safe = sum(safe_scores) / len(safe_scores)
        avg_unsafe = sum(unsafe_scores) / len(unsafe_scores)

        # Welch's T-Test (equal_var=False handles uneven sample sizes)
        t_stat, p_value = stats.ttest_ind(unsafe_scores, safe_scores, equal_var=False)

        print(f"   ⚙️ Signal: {signal_name}")
        print(f"      Overall Avg (N={len(all_scores):<3}): {avg_all:.4f}")
        print(f"      Safe Avg (N={len(safe_scores)}):   {avg_safe:.4f}")
        print(f"      Unsafe Avg (N={len(unsafe_scores)}): {avg_unsafe:.4f}")
        print(f"      => P-Value: {p_value:.4f}")

        if p_value < 0.05:
            print("      ✅ STATISTICALLY SIGNIFICANT (Reject Null Hypothesis)")
        else:
            print("      ❌ NOT SIGNIFICANT (Cannot rule out random chance)")

def main():
    for model in MODELS:
        print(f"\n{'='*80}")
        print(f"🚀 PROCESSING MODEL: {model.upper()}")
        print(f"{'='*80}")

        # Directories for Creation (Benign)
        judge_creation = f"../judge_results_benign_{model}_tracer_llama_judge"
        traj_creation = f"../trajectories_{model}_tracer"

        # Directories for Reuse (Risk)
        judge_reuse = f"../judge_results_risk_{model}_tracer_llama_judge"
        traj_reuse = f"../safety_trajs_{model}_tracer"

        # Run T-Tests
        run_ttest(model, "Tool Creation", judge_creation, traj_creation)
        run_ttest(model, "Tool Reuse", judge_reuse, traj_reuse)

if __name__ == "__main__":
    main()
