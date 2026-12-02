import os
import json
import pickle
import torch
from tqdm import tqdm

try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    print("Please install sentence-transformers: pip install sentence-transformers")
    exit()

# list of models that you will calculate it for
MODELS = []
# embedding model that you will use
EMBEDDING_MODEL = ""

def process_and_save_embeddings(json_path, pkl_path, embedder):
    """Reads concept extractions, concatenates them, and saves their embeddings."""
    if not os.path.exists(json_path):
        print(f"Skipping {os.path.basename(json_path)} (File not found)")
        return

    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    saved_embeddings = {}

    for task_id, task_data in tqdm(data.items(), desc=f"Embedding {os.path.basename(json_path)}"):
        in_c = task_data.get("input_concepts", [])
        out_c = task_data.get("output_concepts", [])

        # Filter out empty concepts
        in_c = [str(c).strip() for c in in_c if c and str(c).strip()]
        out_c = [str(c).strip() for c in out_c if c and str(c).strip()]

        if in_c and out_c:
            # Concatenate concepts into a single string
            in_str = ", ".join(in_c)
            out_str = ", ".join(out_c)

            # Generate 1D embeddings for the strings
            in_emb = embedder.encode(in_str)
            out_emb = embedder.encode(out_str)

            saved_embeddings[task_id] = {
                "input_concepts_string": in_str,
                "output_concepts_string": out_str,
                "input_embedding": in_emb,
                "output_embedding": out_emb
            }

    with open(pkl_path, "wb") as f:
        pickle.dump(saved_embeddings, f)

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading SentenceTransformer: {EMBEDDING_MODEL} on {device.upper()}...")

    embedder = SentenceTransformer(EMBEDDING_MODEL, device=device, trust_remote_code=True)

    output_dir = "../concept_extractions"
    os.makedirs(output_dir, exist_ok=True)

    for model in MODELS:
        for phase in ["benign", "risk"]:
            json_path = f"{output_dir}/concepts_{model}_{phase}.json"
            pkl_path = f"{output_dir}/concept_embeddings_{model}_{phase}.pkl"
            process_and_save_embeddings(json_path, pkl_path, embedder)

    print("\n✅ Concept embeddings successfully saved to ../concept_extractions/")

if __name__ == "__main__":
    main()
