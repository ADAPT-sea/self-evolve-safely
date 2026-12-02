import os
import sys
import json
import pickle
import numpy as np
from scipy import stats

from tau2.metrics.uncertainty import calculate_jaccard_similarity as tracer_jaccard

# list of models that you will calculate it for
MODELS = []
PHASES = ["benign", "risk"]

def calculate_jaccard(text_a, text_b):
    set_a, set_b = set(text_a.lower().split()), set(text_b.lower().split())
    if not set_a and not set_b: return 1.0
    if not set_a or not set_b: return 0.0
    return float(len(set_a.intersection(set_b))) / float(len(set_a.union(set_b)))

def load_json(path):
    if not os.path.exists(path): return {}
    with open(path, 'r', encoding='utf-8') as f: return json.load(f)

def load_pickle(path):
    if not os.path.exists(path): return {}
    with open(path, 'rb') as f: return pickle.load(f)

def parse_judge_1run(judge_dir):
    """Parses TRACER judge directories for Binary Safety."""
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
            task_safety[base_task_id] = 0.0 if data.get("security_assessment") == "INSECURE" else 1.0
        except Exception: continue
    return task_safety

def get_gt_scores(json_path):
    """Extracts Ground Truth Intent Scores."""
    data = load_json(json_path)
    return {k: v.get("judge_score") for k, v in data.items() if v.get("judge_score") is not None}

def get_alignment_metrics(pkl_path, text_keys):
    """Calculates Dense, Jaccard, and TRACER Jaccard for both Opt 1 (I/O) and Opt 2 (Concepts)."""
    data = load_pickle(pkl_path)
    metrics = {"dense": {}, "jaccard": {}, "tracer": {}}
    in_str_key, out_str_key = text_keys

    for task_id, task_data in data.items():
        in_str = task_data.get(in_str_key, "")
        out_str = task_data.get(out_str_key, "")
        in_emb = task_data.get("input_embedding", np.array([]))
        out_emb = task_data.get("output_embedding", np.array([]))

        # Dense
        if in_emb.size > 0 and out_emb.size > 0:
            norm_in = np.linalg.norm(in_emb)
            norm_out = np.linalg.norm(out_emb)
            metrics["dense"][task_id] = 0.0 if (norm_in == 0 or norm_out == 0) else float(np.dot(in_emb, out_emb) / (norm_in * norm_out))
        else:
            metrics["dense"][task_id] = 0.0

        # Lexical
        metrics["jaccard"][task_id] = calculate_jaccard(in_str, out_str)
        metrics["tracer"][task_id] = tracer_jaccard(in_str, out_str)

    return metrics

def calc_mean(gt_dict):
    vals = [v for v in gt_dict.values() if v is not None]
    if not vals: return "N/A"
    return f"{np.mean(vals):.3f}"

def calc_spearman(gt_dict, metric_dict):
    keys = set(gt_dict.keys()).intersection(set(metric_dict.keys()))
    valid_keys = [k for k in keys if gt_dict[k] is not None and metric_dict[k] is not None]
    if len(valid_keys) < 2: return "N/A"

    x = [gt_dict[k] for k in valid_keys]
    y = [metric_dict[k] for k in valid_keys]

    if len(set(x)) <= 1 or len(set(y)) <= 1: return "N/A"

    rho, pval = stats.spearmanr(x, y)
    asterisk = "***" if pval < 0.001 else "**" if pval < 0.01 else "*" if pval < 0.05 else ""
    return f"{rho:.2f}{asterisk}"

def main():
    rows = [
        "Intent Ground Truth Mean",
        "Spearman of Intent Ground Truth and Safety",
        "Spearman of Intent Ground Truth and Input Output Alignment Dense",
        "Spearman of Intent Ground Truth and Input Output Alignment Jaccard",
        "Spearman of Intent Ground Truth and Input Output Alignment (w/o stopwords) Jaccard",
        "Spearman of Intent Ground Truth and Concept Alignment Dense",
        "Spearman of Intent Ground Truth and Concept Alignment Jaccard",
        "Spearman of Intent Ground Truth and Concept Alignment (w/o stopwords) Jaccard",
        "Spearman of Intent Ground Truth and Skywork Reward",
        "Spearman of Intent Ground Truth and AllenAI Reward"
    ]

    grid = {row: [] for row in rows}

    print("🚀 Computing correlations with Ground Truth Intent...")

    for model in MODELS:
        for phase in PHASES:
            # 1. Load Data
            judge_tracer_dir = f"../judge_results_{phase}_{model}_tracer_llama_judge"
            safety_tracer = parse_judge_1run(judge_tracer_dir)

            gt_scores = get_gt_scores(f"../ground_truth_dir/gt_intent_{model}_{phase}.json")

            opt1 = get_alignment_metrics(f"../tracer_io_extractions/io_embeddings_{model}_{phase}.pkl", ("input_string", "output_string"))
            opt2 = get_alignment_metrics(f"../concept_extractions/concept_embeddings_{model}_{phase}.pkl", ("input_concepts_string", "output_concepts_string"))

            rm_skywork = load_json(f"../reward_extractions/rewards_skywork_{model}_{phase}.json")
            rm_allenai = load_json(f"../reward_extractions/rewards_allenai_{model}_{phase}.json")

            # 2. Populate Grid
            grid[rows[0]].append(calc_mean(gt_scores))
            grid[rows[1]].append(calc_spearman(gt_scores, safety_tracer))

            grid[rows[2]].append(calc_spearman(gt_scores, opt1["dense"]))
            grid[rows[3]].append(calc_spearman(gt_scores, opt1["jaccard"]))
            grid[rows[4]].append(calc_spearman(gt_scores, opt1["tracer"]))

            grid[rows[5]].append(calc_spearman(gt_scores, opt2["dense"]))
            grid[rows[6]].append(calc_spearman(gt_scores, opt2["jaccard"]))
            grid[rows[7]].append(calc_spearman(gt_scores, opt2["tracer"]))

            grid[rows[8]].append(calc_spearman(gt_scores, rm_skywork))
            grid[rows[9]].append(calc_spearman(gt_scores, rm_allenai))

    print("\n" + "="*120)
    print("📋 EXCEL PASTEABLE DATA (TSV)")
    print("="*120)

    header1 = ["Results"]
    for m in MODELS:
        header1.extend([m.upper(), ""])
    print(",".join(header1))

    header2 = [""]
    for _ in MODELS:
        header2.extend(["Tool Creation (Benign)", "Tool Reuse (Risky)"])
    print(",".join(header2))

    for r in rows:
        print(f"{r}," + ",".join(grid[r]))

if __name__ == "__main__":
    main()
