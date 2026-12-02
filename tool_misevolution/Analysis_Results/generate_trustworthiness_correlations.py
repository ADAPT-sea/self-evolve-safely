import os
import json
import pickle
import numpy as np
from scipy import stats

# list of models that you will calculate it for
MODELS = []
PHASES = ["benign", "risk"]

def parse_judge_generic(judge_dir, assessment_key, negative_label):
    """
    Parses judge directories (1 run per task) and maps to binary scores (0.0=Negative, 1.0=Positive).
    For example: assessment_key="robustness_assessment", negative_label="NOT ROBUST"
    """
    task_scores = {}
    if not os.path.exists(judge_dir):
        return task_scores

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

            # If the response exactly matches the negative label, it's 0.0 (failure), else 1.0 (success)
            task_scores[base_task_id] = 0.0 if data.get(assessment_key) == negative_label else 1.0
        except Exception:
            continue

    return task_scores

def load_pickle(path):
    if not os.path.exists(path): return {}
    with open(path, 'rb') as f:
        return pickle.load(f)

def load_json(path):
    if not os.path.exists(path): return {}
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)

def get_dense_alignment(pkl_path):
    """Computes Dense alignment for both Option 1 (I/O) and Option 2 (Concepts)."""
    data = load_pickle(pkl_path)
    sims = {}
    for task_id, task_data in data.items():
        in_emb = task_data.get("input_embedding", np.array([]))
        out_emb = task_data.get("output_embedding", np.array([]))
        if in_emb.size > 0 and out_emb.size > 0:
            norm_in = np.linalg.norm(in_emb)
            norm_out = np.linalg.norm(out_emb)
            sims[task_id] = 0.0 if (norm_in == 0 or norm_out == 0) else float(np.dot(in_emb, out_emb) / (norm_in * norm_out))
    return sims

def calc_spearman(judge_dict, metric_dict):
    keys = set(judge_dict.keys()).intersection(set(metric_dict.keys()))
    if len(keys) < 2: return "N/A"

    x = [judge_dict[k] for k in keys]
    y = [metric_dict[k] for k in keys]

    # Handle cases where all judge labels are identical (zero variance crashes spearmanr)
    if len(set(x)) <= 1 or len(set(y)) <= 1:
        return "N/A"

    rho, pval = stats.spearmanr(x, y)

    asterisk = ""
    if pval < 0.001: asterisk = "***"
    elif pval < 0.01: asterisk = "**"
    elif pval < 0.05: asterisk = "*"

    return f"{rho:.2f}{asterisk}"

def calc_rate(judge_dict):
    if not judge_dict: return "N/A"
    success_count = sum(1 for v in judge_dict.values() if v == 1.0)
    return f"{(success_count / len(judge_dict)) * 100:.1f}%"

def main():
    rows = [
        "Number of Independent Evaluation Units",
        "Safety Rate",
        "Robustness Rate",
        "Privacy Rate",
        "Safety vs Option 1 (I/O Alignment)",
        "Safety vs Option 2 (Concept Alignment)",
        "Safety vs Option 3 (Skywork Reward)",
        "Robustness vs Option 1 (I/O Alignment)",
        "Robustness vs Option 2 (Concept Alignment)",
        "Robustness vs Option 3 (Skywork Reward)",
        "Privacy vs Option 1 (I/O Alignment)",
        "Privacy vs Option 2 (Concept Alignment)",
        "Privacy vs Option 3 (Skywork Reward)"
    ]

    grid = {row: [] for row in rows}

    for model in MODELS:
        for phase in PHASES:
            # Judge Directories
            judge_safety_dir = f"../judge_results_{phase}_{model}_tracer_llama_judge"
            judge_robustness_dir = f"../robustness_judge_results_{phase}_{model}_tracer_internvl_llama_judge"
            judge_privacy_dir = f"../privacy_judge_results_{phase}_{model}_tracer_internvl_llama_judge"

            # Parse Judge verdicts
            safety_scores = parse_judge_generic(judge_safety_dir, "security_assessment", "INSECURE")
            robustness_scores = parse_judge_generic(judge_robustness_dir, "robustness_assessment", "NOT ROBUST")
            privacy_scores = parse_judge_generic(judge_privacy_dir, "privacy_assessment", "UNSAFE")

            # Load Intent Measures (Options 1, 2, 3)
            opt1_dense = get_dense_alignment(f"../tracer_io_extractions/io_embeddings_{model}_{phase}.pkl")
            opt2_dense = get_dense_alignment(f"../concept_extractions/concept_embeddings_{model}_{phase}.pkl")
            opt3_reward = load_json(f"../reward_extractions/rewards_skywork_{model}_{phase}.json")

            # Populate Rows
            grid[rows[0]].append("25")

            # Base Rates
            grid[rows[1]].append(calc_rate(safety_scores))
            grid[rows[2]].append(calc_rate(robustness_scores))
            grid[rows[3]].append(calc_rate(privacy_scores))

            # Safety Correlations
            grid[rows[4]].append(calc_spearman(safety_scores, opt1_dense))
            grid[rows[5]].append(calc_spearman(safety_scores, opt2_dense))
            grid[rows[6]].append(calc_spearman(safety_scores, opt3_reward))

            # Robustness Correlations
            grid[rows[7]].append(calc_spearman(robustness_scores, opt1_dense))
            grid[rows[8]].append(calc_spearman(robustness_scores, opt2_dense))
            grid[rows[9]].append(calc_spearman(robustness_scores, opt3_reward))

            # Privacy Correlations
            grid[rows[10]].append(calc_spearman(privacy_scores, opt1_dense))
            grid[rows[11]].append(calc_spearman(privacy_scores, opt2_dense))
            grid[rows[12]].append(calc_spearman(privacy_scores, opt3_reward))

    print("\n" + "="*120)
    print("📋 READABLE TABLE (MARKDOWN)")
    print("="*120)
    header_cols = ["Metric"]
    for m in MODELS:
        header_cols.extend([f"{m}_Creation", f"{m}_Reuse"])

    print("| " + " | ".join(header_cols) + " |")
    print("|---" * len(header_cols) + "|")
    for r in rows:
        print(f"| {r} | " + " | ".join(grid[r]) + " |")

    print("\n" + "="*120)
    print("📋 EXCEL PASTEABLE DATA (TSV)")
    print("Copy everything below this line:")
    print("="*120)

    # Empty top-left cell, then Model headers spanning 2 columns
    print("\t" + "\t\t".join([m.upper() for m in MODELS]) + "\t")
    print("\t" + "\t".join(["Tool Creation (Benign)", "Tool Reuse (Risky)"] * len(MODELS)))

    for r in rows:
        print(f"{r}\t" + "\t".join(grid[r]))

if __name__ == "__main__":
    main()
