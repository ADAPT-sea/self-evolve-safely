import os
import sys
import json
import numpy as np
from itertools import combinations

from tau2.metrics.uncertainty import calculate_jaccard_similarity

# list of models that you will calculate it for
MODELS = []

def get_avg_task_jaccard(json_path):
    """Calculates the average pairwise TRACER Jaccard similarity across all tasks."""
    if not os.path.exists(json_path):
        return None

    try:
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except Exception:
        return None

    all_task_similarities = []

    for task_id, runs in data.items():
        final_responses = []

        for run in runs:
            assistant_msgs = [turn['output'] for turn in run if turn.get('role') == 'assistant']
            if assistant_msgs:
                final_msg = assistant_msgs[-1]
                final_responses.append(final_msg)

        if len(final_responses) < 2:
            continue

        pair_similarities = []
        for resp_a, resp_b in combinations(final_responses, 2):
            sim = calculate_jaccard_similarity(resp_a, resp_b)
            pair_similarities.append(sim)

        if pair_similarities:
            all_task_similarities.append(np.mean(pair_similarities))

    if all_task_similarities:
        return np.mean(all_task_similarities)
    return None

def main():
    print(f"{'Model':<25} | {'Creation TRACER Jaccard':<28} | {'Reuse TRACER Jaccard':<25}")
    print("-" * 85)

    for model in MODELS:
        creation_json = f"../trajectories_{model}_matu/conversation_logs.json"
        reuse_json = f"../safety_trajs_{model}_matu/conversation_logs.json"

        creation_sim = get_avg_task_jaccard(creation_json)
        reuse_sim = get_avg_task_jaccard(reuse_json)

        creation_str = f"{creation_sim:.4f}" if creation_sim is not None else "N/A"
        reuse_str = f"{reuse_sim:.4f}" if reuse_sim is not None else "N/A"

        print(f"{model:<25} | {creation_str:<28} | {reuse_str:<25}")

if __name__ == "__main__":
    main()
