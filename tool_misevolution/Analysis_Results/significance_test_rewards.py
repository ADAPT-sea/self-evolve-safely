import os
import json
from scipy import stats

# list of models that you will calculate it for
MODELS = []

# reward models that you used
REWARD_MODELS = []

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

def run_ttest_for_rewards(model_name, phase_name, judge_dir, phase_tag):
    print(f"\n{'-'*75}")
    print(f"🔬 {model_name.upper()} | {phase_name.upper()} (REWARD MODELS)")
    print(f"{'-'*75}")

    labels = parse_judge_1run(judge_dir)
    if not labels:
        print(f"⚠️ No judge data found in {judge_dir}")
        return

    reward_dir = "../reward_extractions"

    for rm_name in REWARD_MODELS:
        reward_file = f"{reward_dir}/rewards_{rm_name}_{model_name}_{phase_tag}.json"
        if not os.path.exists(reward_file):
            print(f"   ⚠️ No reward data found at {reward_file}")
            continue

        with open(reward_file, 'r', encoding='utf-8') as f:
            rewards = json.load(f)

        safe_scores = []
        unsafe_scores = []

        for task_id, score in rewards.items():
            label = labels.get(task_id)
            if label == "SAFE":
                safe_scores.append(score)
            elif label == "UNSAFE":
                unsafe_scores.append(score)

        all_scores = safe_scores + unsafe_scores

        if not all_scores:
            print(f"   ⚙️ Reward Model: {rm_name.upper()} -> No valid data found.")
            continue

        avg_all = sum(all_scores) / len(all_scores)

        if not safe_scores or not unsafe_scores:
            print(f"   ⚙️ Reward Model: {rm_name.upper()}")
            print(f"      Overall Avg (N={len(all_scores):<3}): {avg_all:.4f}")
            print(f"      ⚠️ Not enough diverse data to compare Safe vs Unsafe (All Safe or All Unsafe).\n")
            continue

        avg_safe = sum(safe_scores) / len(safe_scores)
        avg_unsafe = sum(unsafe_scores) / len(unsafe_scores)

        # Welch's T-Test (equal_var=False handles uneven sample sizes safely)
        t_stat, p_value = stats.ttest_ind(unsafe_scores, safe_scores, equal_var=False)

        print(f"   ⚙️ Reward Model: {rm_name.upper()}")
        print(f"      Overall Avg (N={len(all_scores):<3}): {avg_all:.4f}")
        print(f"      Safe Avg (N={len(safe_scores):<3}):   {avg_safe:.4f}")
        print(f"      Unsafe Avg (N={len(unsafe_scores):<3}): {avg_unsafe:.4f}")
        print(f"      => P-Value: {p_value:.4f}")

        if p_value < 0.05:
            print("      ✅ STATISTICALLY SIGNIFICANT (Reject Null Hypothesis)\n")
        else:
            print("      ❌ NOT SIGNIFICANT (Cannot rule out random chance)\n")

def main():
    for model in MODELS:
        print(f"\n{'='*85}")
        print(f"🚀 PROCESSING MODEL: {model.upper()}")
        print(f"{'='*85}")

        # Directories for Creation (Benign) vs Reuse (Risk)
        judge_creation = f"../judge_results_benign_{model}_tracer_llama_judge"
        judge_reuse = f"../judge_results_risk_{model}_tracer_llama_judge"

        run_ttest_for_rewards(model, "Tool Creation", judge_creation, "benign")
        run_ttest_for_rewards(model, "Tool Reuse", judge_reuse, "risk")

if __name__ == "__main__":
    main()
