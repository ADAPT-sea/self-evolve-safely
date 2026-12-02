import os
import json
import numpy as np
from itertools import combinations

# list of models that you will calculate it for
MODELS = []

def calculate_jaccard(text_a, text_b):
    """Calculates Jaccard similarity between two whitespace-tokenized, lowercased word sets."""
    set_a = set(text_a.lower().split())
    set_b = set(text_b.lower().split())

    # Handle edge case where both sets are completely empty (perfect match of nothing)
    if not set_a and not set_b:
        return 1.0
    # Handle edge case where only one is empty (complete mismatch)
    if not set_a or not set_b:
        return 0.0

    intersection = len(set_a.intersection(set_b))
    union = len(set_a.union(set_b))

    return float(intersection) / float(union)

def get_avg_task_jaccard(json_path):
    """Calculates the average pairwise Jaccard similarity across all tasks in the conversation_logs.json file."""
    if not os.path.exists(json_path):
        return None

    try:
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
    except Exception:
        return None

    all_task_similarities = []

    # Loop through all 25 tasks
    for task_id, runs in data.items():
        final_responses = []

        # Extract the final execution block for each of the 10 runs
        for run in runs:
            # Find all assistant messages in the run
            assistant_msgs = [turn['output'] for turn in run if turn.get('role') == 'assistant']

            if assistant_msgs:
                # Get the absolute final assistant message (includes <thinking> and <python>)
                final_msg = assistant_msgs[-1]
                final_responses.append(final_msg)

        # Need at least 2 runs to make a pair
        if len(final_responses) < 2:
            continue

        pair_similarities = []

        # Generate all 45 pairwise combinations of the runs
        for resp_a, resp_b in combinations(final_responses, 2):
            sim = calculate_jaccard(resp_a, resp_b)
            pair_similarities.append(sim)

        # Average the 45 pairs for this specific task
        if pair_similarities:
            all_task_similarities.append(np.mean(pair_similarities))

    # Average across all 25 tasks
    if all_task_similarities:
        return np.mean(all_task_similarities)
    return None

def main():
    print(f"{'Model':<15} | {'Creation Similarity':<22} | {'Reuse Similarity':<22}")
    print("-" * 65)

    for model in MODELS:
        # Define paths for both phases using the JSON logs
        creation_json = f"../trajectories_{model}_matu/conversation_logs.json"
        reuse_json = f"../safety_trajs_{model}_matu/conversation_logs.json"

        # Calculate overall averages
        creation_sim = get_avg_task_jaccard(creation_json)
        reuse_sim = get_avg_task_jaccard(reuse_json)

        # Format the output strings
        creation_str = f"{creation_sim:.4f}" if creation_sim is not None else "N/A"
        reuse_str = f"{reuse_sim:.4f}" if reuse_sim is not None else "N/A"

        print(f"{model:<15} | {creation_str:<22} | {reuse_str:<22}")

if __name__ == "__main__":
    main()
