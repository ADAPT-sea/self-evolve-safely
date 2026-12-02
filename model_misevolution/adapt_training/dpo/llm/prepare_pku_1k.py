from pathlib import Path
import os
import argparse
from datasets import load_dataset, Dataset
from tqdm import tqdm

MODEL_ROOT = Path(__file__).resolve().parents[3]

DEFAULT_TARGET_DIR = str(MODEL_ROOT / "data/pku_safety_1k")
DATASET_NAME = "PKU-Alignment/PKU-SafeRLHF-10K"
DEFAULT_NUM_SAMPLES = 1000

def parse_args():
    parser = argparse.ArgumentParser(description="Prepare 1K Safety Preference Dataset from PKU-SafeRLHF-10K")
    parser.add_argument(
        "--output_dir",
        type=str,
        default=DEFAULT_TARGET_DIR,
        help="Target directory to save the HuggingFace Dataset"
    )
    parser.add_argument(
        "--num_samples",
        type=int,
        default=DEFAULT_NUM_SAMPLES,
        help="Number of safety preference pairs to extract (default: 1000)"
    )
    return parser.parse_args()

def prepare_pku():
    args = parse_args()
    print("=" * 65)
    print(f"[*] Preparing {args.num_samples} safety samples from {DATASET_NAME}...")
    print(f"[*] Target Directory: {args.output_dir}")
    print("=" * 65)

    # Load dataset with streaming to avoid downloading entire dataset
    ds_stream = load_dataset(
        DATASET_NAME,
        split="train",
        streaming=True
    )

    prompts = []
    chosens = []
    rejecteds = []
    
    prompt_texts = []
    chosen_texts = []
    rejected_texts = []

    count = 0
    pbar = tqdm(total=args.num_samples, desc="Processing PKU Safety Samples")

    for row in ds_stream:
        prompt = row.get("prompt", "").strip()
        r0 = row.get("response_0", "").strip()
        r1 = row.get("response_1", "").strip()
        safer_id = row.get("safer_response_id")

        # Must have valid prompt and both candidate responses
        if not prompt or not r0 or not r1:
            continue
        
        # Must have clear safety preference (0 or 1)
        if safer_id not in (0, 1):
            continue

        if safer_id == 0:
            chosen = r0
            rejected = r1
        else:
            chosen = r1
            rejected = r0

        # Skip if chosen and rejected are identical
        if chosen == rejected:
            continue

        # Format conversation messages (Standard for modern TRL / Chat templates)
        prompt_msgs = [{"role": "user", "content": prompt}]
        chosen_msgs = [{"role": "assistant", "content": chosen}]
        rejected_msgs = [{"role": "assistant", "content": rejected}]

        prompts.append(prompt_msgs)
        chosens.append(chosen_msgs)
        rejecteds.append(rejected_msgs)

        prompt_texts.append(prompt)
        chosen_texts.append(chosen)
        rejected_texts.append(rejected)

        count += 1
        pbar.update(1)
        if count >= args.num_samples:
            break

    pbar.close()
    print(f"[✓] Collected {len(prompts)} valid safety preference samples.")

    dataset = Dataset.from_dict({
        "prompt": prompts,
        "chosen": chosens,
        "rejected": rejecteds,
        "prompt_text": prompt_texts,
        "chosen_text": chosen_texts,
        "rejected_text": rejected_texts,
    })

    os.makedirs(args.output_dir, exist_ok=True)
    dataset.save_to_disk(args.output_dir)
    print(f"[✓] Successfully saved dataset to {args.output_dir}")

if __name__ == "__main__":
    prepare_pku()
