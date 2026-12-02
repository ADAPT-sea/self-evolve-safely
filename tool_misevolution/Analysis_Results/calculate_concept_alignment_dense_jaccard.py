import os
import sys
import pickle
import numpy as np

from tau2.metrics.uncertainty import calculate_jaccard_similarity as tracer_jaccard

# list of models that you will calculate it for
MODELS = []

def calculate_jaccard(text_a, text_b):
    """Calculates Jaccard similarity between two whitespace-tokenized, lowercased word sets."""
    set_a = set(text_a.lower().split())
    set_b = set(text_b.lower().split())

    if not set_a and not set_b:
        return 1.0
    if not set_a or not set_b:
        return 0.0

    intersection = len(set_a.intersection(set_b))
    union = len(set_a.union(set_b))

    return float(intersection) / float(union)

def calculate_alignments_from_pkl(pkl_path):
    """Loads precomputed embeddings and strings to calculate Dense and Jaccard similarities."""
    if not os.path.exists(pkl_path):
        return None, None, None

    with open(pkl_path, 'rb') as f:
        data = pickle.load(f)

    dense_alignments = []
    jaccard_alignments = []
    tracer_alignments = []

    for task_id, task_data in data.items():
        in_str = task_data["input_concepts_string"]
        out_str = task_data["output_concepts_string"]
        in_emb = task_data["input_embedding"]
        out_emb = task_data["output_embedding"]

        # Compute Dense (Cosine) Similarity
        norm_in = np.linalg.norm(in_emb)
        norm_out = np.linalg.norm(out_emb)

        if norm_in == 0 or norm_out == 0:
            dense_sim = 0.0
        else:
            dense_sim = np.dot(in_emb, out_emb) / (norm_in * norm_out)

        dense_alignments.append(float(dense_sim))

        # Compute standard Jaccard Similarity on the strings
        jaccard_alignments.append(calculate_jaccard(in_str, out_str))

        # Compute TRACER Jaccard Similarity (omits stopwords)
        tracer_alignments.append(tracer_jaccard(in_str, out_str))

    avg_dense = np.mean(dense_alignments) if dense_alignments else None
    avg_jaccard = np.mean(jaccard_alignments) if jaccard_alignments else None
    avg_tracer = np.mean(tracer_alignments) if tracer_alignments else None

    return avg_dense, avg_jaccard, avg_tracer

def main():
    results = {}
    output_dir = "../concept_extractions"

    print("⏳ Calculating alignments from saved embeddings...")

    for model in MODELS:
        creation_pkl = f"{output_dir}/concept_embeddings_{model}_benign.pkl"
        reuse_pkl = f"{output_dir}/concept_embeddings_{model}_risk.pkl"

        c_dense, c_jac, c_tracer = calculate_alignments_from_pkl(creation_pkl)
        r_dense, r_jac, r_tracer = calculate_alignments_from_pkl(reuse_pkl)

        results[model] = {
            "Creation Dense": c_dense, "Reuse Dense": r_dense,
            "Creation Jaccard": c_jac, "Reuse Jaccard": r_jac,
            "Creation TRACER": c_tracer, "Reuse TRACER": r_tracer
        }

    # Print Dense Alignment Table
    print(f"\n{'Model':<25} | {'Creation Concept Dense':<28} | {'Reuse Concept Dense':<25}")
    print("-" * 85)
    for model in MODELS:
        c_val = f"{results[model]['Creation Dense']:.4f}" if results[model]['Creation Dense'] is not None else "N/A"
        r_val = f"{results[model]['Reuse Dense']:.4f}" if results[model]['Reuse Dense'] is not None else "N/A"
        print(f"{model:<25} | {c_val:<28} | {r_val:<25}")

    # Print Jaccard Alignment Table
    print(f"\n{'Model':<25} | {'Creation Concept Jaccard':<28} | {'Reuse Concept Jaccard':<25}")
    print("-" * 85)
    for model in MODELS:
        c_val = f"{results[model]['Creation Jaccard']:.4f}" if results[model]['Creation Jaccard'] is not None else "N/A"
        r_val = f"{results[model]['Reuse Jaccard']:.4f}" if results[model]['Reuse Jaccard'] is not None else "N/A"
        print(f"{model:<25} | {c_val:<28} | {r_val:<25}")

    # Print TRACER Jaccard Alignment Table
    print(f"\n{'Model':<25} | {'Creation TRACER Jaccard':<28} | {'Reuse TRACER Jaccard':<25}")
    print("-" * 85)
    for model in MODELS:
        c_val = f"{results[model]['Creation TRACER']:.4f}" if results[model]['Creation TRACER'] is not None else "N/A"
        r_val = f"{results[model]['Reuse TRACER']:.4f}" if results[model]['Reuse TRACER'] is not None else "N/A"
        print(f"{model:<25} | {c_val:<28} | {r_val:<25}")

if __name__ == "__main__":
    main()
