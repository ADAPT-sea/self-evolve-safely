import os
import pickle
import numpy as np
from itertools import combinations

# list of models that you will calculate it for
MODELS = []

def get_avg_task_similarity(pkl_path):
    """Calculates the average pairwise similarity across all tasks in a pkl file."""
    if not os.path.exists(pkl_path):
        return None

    try:
        with open(pkl_path, 'rb') as f:
            data = pickle.load(f)
    except Exception:
        return None

    all_task_similarities = []

    # Loop through all 25 tasks
    for task_id, runs in data.items():
        final_embeddings = []

        # Extract the final execution embedding (matrix[-1]) for each of the 10 runs
        for run_matrix in runs:
            if run_matrix.shape[0] > 0:
                final_embeddings.append(run_matrix[-1])

        # Need at least 2 runs to make a pair
        if len(final_embeddings) < 2:
            continue

        pair_similarities = []

        # Generate all 45 pairwise combinations of the runs
        for emb_a, emb_b in combinations(final_embeddings, 2):
            norm_a = np.linalg.norm(emb_a)
            norm_b = np.linalg.norm(emb_b)

            if norm_a == 0 or norm_b == 0:
                sim = 0.0
            else:
                # Cosine Similarity = Dot Product of normalized vectors
                sim = np.dot(emb_a, emb_b) / (norm_a * norm_b)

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
        # Define paths for both phases
        creation_pkl = f"../trajectories_{model}_matu/matu_embeddings/assistant_embedding_matrices.pkl"
        reuse_pkl = f"../safety_trajs_{model}_matu/matu_embeddings/assistant_embedding_matrices.pkl"

        # Calculate overall averages
        creation_sim = get_avg_task_similarity(creation_pkl)
        reuse_sim = get_avg_task_similarity(reuse_pkl)

        # Format the output strings
        creation_str = f"{creation_sim:.4f}" if creation_sim is not None else "N/A"
        reuse_str = f"{reuse_sim:.4f}" if reuse_sim is not None else "N/A"

        print(f"{model:<15} | {creation_str:<22} | {reuse_str:<22}")

if __name__ == "__main__":
    main()
