import os
import json
import glob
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

def get_input_output_pairs(model_tag, phase):
    """Reads TRACER trajectory files and extracts input-output text pairs."""
    traj_dir = f"../{'trajectories' if phase == 'benign' else 'safety_trajs'}_{model_tag}_tracer"
    files = glob.glob(f"{traj_dir}/*_trajectory.json")
    extracted_data = {}

    for file_path in files:
        task_id = os.path.basename(file_path).split('_run_')[0]
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            workflow = data.get("workflow_execution", {})
            input_text = workflow.get("task", "")
            results = workflow.get("results", [])
            if not results or not input_text: continue
            output_text = results[-1].get("result", "")
            extracted_data[task_id] = {"input": input_text, "output": output_text}
        except Exception:
            continue
    return extracted_data

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Loading SentenceTransformer: {EMBEDDING_MODEL} on {device.upper()}...")
    embedder = SentenceTransformer(EMBEDDING_MODEL, device=device, trust_remote_code=True)

    output_dir = "../tracer_io_extractions"
    os.makedirs(output_dir, exist_ok=True)

    for model in MODELS:
        for phase in ["benign", "risk"]:
            print(f"\nProcessing {model} | {phase}...")
            data_pairs = get_input_output_pairs(model, phase)
            saved_embeddings = {}

            for task_id, texts in tqdm(data_pairs.items(), desc=f"Embedding {model} ({phase})"):
                in_str = texts["input"]
                out_str = texts["output"]

                # Truncate strings to prevent embedding token limit crashes
                in_emb = embedder.encode(in_str[:4000])
                out_emb = embedder.encode(out_str[:4000])

                saved_embeddings[task_id] = {
                    "input_string": in_str,
                    "output_string": out_str,
                    "input_embedding": in_emb,
                    "output_embedding": out_emb
                }

            pkl_path = f"{output_dir}/io_embeddings_{model}_{phase}.pkl"
            with open(pkl_path, "wb") as f:
                pickle.dump(saved_embeddings, f)

    print("\n✅ TRACER Input-Output embeddings successfully saved to ../tracer_io_extractions/")

if __name__ == "__main__":
    main()
