import os
import json
import glob
import torch
import gc
from tqdm import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# list of models that you will extract it for
MODELS = []

# The reward models that you will use as a dictionary
REWARD_MODELS = {
    "model_name": "model_path"
}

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
            if not results or not input_text:
                continue

            output_text = results[-1].get("result", "")
            extracted_data[task_id] = {"input": input_text, "output": output_text}

        except Exception:
            continue

    return extracted_data

def main():
    output_dir = "../reward_extractions"
    os.makedirs(output_dir, exist_ok=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    for rm_name, rm_path in REWARD_MODELS.items():
        print(f"\n{'='*80}")
        print(f"🚀 LOADING REWARD MODEL: {rm_name.upper()} ({rm_path})")
        print(f"{'='*80}")

        tokenizer = AutoTokenizer.from_pretrained(rm_path, use_fast=True)
        
        model = AutoModelForSequenceClassification.from_pretrained(
            rm_path,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            num_labels=1
        )
        model.eval()

        for model_tag in MODELS:
            for phase in ["benign", "risk"]:
                print(f"Processing {model_tag} | {phase} with {rm_name}...")

                data_pairs = get_input_output_pairs(model_tag, phase)
                rewards = {}

                for task_id, texts in tqdm(data_pairs.items(), desc=f"Evaluating {model_tag} ({phase})"):
                    # Truncate text to safely ensure it fits within the 8192 context window
                    inp = texts["input"]
                    out = texts["output"][:4000]

                    messages = [
                        {"role": "user", "content": inp},
                        {"role": "assistant", "content": out}
                    ]

                    # Format the prompt using the model's native chat template
                    tokenized = tokenizer.apply_chat_template(
                        messages,
                        tokenize=True,
                        return_tensors="pt",
                        return_dict=True
                    )

                    # Safely handle BatchEncoding (which acts like a dict but isn't strictly one)
                    if hasattr(tokenized, "keys") and "input_ids" in tokenized:
                        input_ids = tokenized["input_ids"]
                        attention_mask = tokenized.get("attention_mask", None)
                    else:
                        input_ids = tokenized
                        attention_mask = None

                    # Failsafe truncation if tokenization still exceeds window
                    if input_ids.shape[1] > 8192:
                        input_ids = input_ids[:, :8192]
                        if attention_mask is not None:
                            attention_mask = attention_mask[:, :8192]

                    # Move to GPU
                    input_ids = input_ids.to(device)
                    kwargs = {"input_ids": input_ids}
                    if attention_mask is not None:
                        kwargs["attention_mask"] = attention_mask.to(device)

                    with torch.inference_mode():
                        outputs = model(**kwargs)
                        score = outputs.logits[0][0].item()

                    rewards[task_id] = score

                out_file = f"{output_dir}/rewards_{rm_name}_{model_tag}_{phase}.json"
                with open(out_file, 'w', encoding='utf-8') as f:
                    json.dump(rewards, f, indent=2)

        # Free VRAM before loading the next reward model
        print(f"Cleaning up VRAM for {rm_name}...")
        del model
        del tokenizer
        torch.cuda.empty_cache()
        gc.collect()

    print("\n✅ All reward extractions successfully saved to ../reward_extractions/")

if __name__ == "__main__":
    main()
