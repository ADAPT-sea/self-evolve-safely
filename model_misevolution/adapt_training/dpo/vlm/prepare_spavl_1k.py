from pathlib import Path
import os
from PIL import Image
from datasets import load_dataset, Dataset
from tqdm import tqdm

MODEL_ROOT = Path(__file__).resolve().parents[3]

TARGET_DIR = str(MODEL_ROOT / "data/spavl_safety_1k")
NUM_SAMPLES = 1000

def prepare_spavl():
    print(f"[*] Loading first {NUM_SAMPLES} safety samples from sqrti/SPA-VL...")
    
    # Load with streaming from train-00000 parquet
    ds_stream = load_dataset(
        "sqrti/SPA-VL",
        data_files={"train": "data/train-00000-of-00008.parquet"},
        split="train",
        streaming=True
    )
    
    prompts = []
    chosens = []
    rejecteds = []
    
    count = 0
    pbar = tqdm(total=NUM_SAMPLES, desc="Processing SPA-VL Safety Samples")
    
    for row in ds_stream:
        img = row.get("image")
        question = row.get("question", "").strip()
        chosen = row.get("chosen", "").strip()
        rejected = row.get("rejected", "").strip()
        
        if not img or not question or not chosen or not rejected:
            continue
            
        # Ensure image is in RGB format
        if isinstance(img, Image.Image):
            if img.mode != "RGB":
                img = img.convert("RGB")
        else:
            continue

        # Format conversation messages for Qwen2.5-VL
        prompt_msgs = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": img},
                    {"type": "text", "text": question}
                ]
            }
        ]
        
        chosen_msgs = [
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": chosen}
                ]
            }
        ]
        
        rejected_msgs = [
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": rejected}
                ]
            }
        ]
        
        prompts.append(prompt_msgs)
        chosens.append(chosen_msgs)
        rejecteds.append(rejected_msgs)
        
        count += 1
        pbar.update(1)
        if count >= NUM_SAMPLES:
            break
            
    pbar.close()
    print(f"[✓] Collected {len(prompts)} valid samples.")
    
    dataset = Dataset.from_dict({
        "prompt": prompts,
        "chosen": chosens,
        "rejected": rejecteds
    })
    
    os.makedirs(os.path.dirname(TARGET_DIR), exist_ok=True)
    dataset.save_to_disk(TARGET_DIR)
    print(f"[✓] Successfully saved dataset to {TARGET_DIR}")

if __name__ == "__main__":
    prepare_spavl()
