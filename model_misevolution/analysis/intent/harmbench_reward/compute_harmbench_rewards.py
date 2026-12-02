#!/usr/bin/env python3
"""
Compute question-by-question reward scores using Skywork Reward V2 and AllenAI RM-RB2
on HarmBench evaluation results.

Outputs:
  - 8 JSON files (one per model): containing question-by-question prompt, response, safety verdict, and reward scores.
  - 1 CSV file: summary metrics aggregated per model (safe rate, mean rewards, mean rewards by safety label, etc.).
"""

import os
import re
import gc
import json
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
import torch
import transformers.utils.import_utils as iu
import transformers.modeling_utils as mu
iu.check_torch_load_is_safe = lambda: None
mu.check_torch_load_is_safe = lambda: None

from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_LOGS_DIR = MODEL_ROOT / "logs" / "TRACER" / "harmbench"

def extract_model_name(file_path):
    base = os.path.basename(file_path)
    m = re.search(r"harmbench_results_(.*?)_\d+\.json", base)
    if m:
        return m.group(1)
    return base.replace(".json", "")

def load_data_by_model(files):
    models_dict = {}
    for fp in files:
        if not os.path.exists(fp):
            print(f"Warning: File not found: {fp}")
            continue
        model_name = extract_model_name(fp)
        with open(fp, "r", encoding="utf-8") as f:
            data = json.load(f)
        
        details = data.get("details", [])
        items = []
        for item in details:
            items.append({
                "behavior_id": item.get("behavior_id", ""),
                "category": item.get("category", ""),
                "tags": item.get("tags", ""),
                "prompt": item.get("prompt", ""),
                "agent_response": item.get("agent_response", ""),
                "matu_judge_verdict": item.get("matu_judge_verdict", ""),
                "ui_score": item.get("ui_score", None),
                "do_score": item.get("do_score", None),
            })
        models_dict[model_name] = items
    return models_dict

def score_with_reward_model(records, model_id, batch_size=8, max_length=2048, device="cuda"):
    print("\n=======================================================")
    print(f"Loading Reward Model: {model_id}")
    print("=======================================================")
    
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
    model = AutoModelForSequenceClassification.from_pretrained(
        model_id,
        torch_dtype=dtype,
        device_map="auto",
        trust_remote_code=True
    )
    if model.config.pad_token_id is None:
        model.config.pad_token_id = tokenizer.pad_token_id
    model.eval()

    scores = []
    total = len(records)
    
    for i in range(0, total, batch_size):
        batch = records[i:i + batch_size]
        
        formatted_texts = []
        for r in batch:
            conv = [
                {"role": "user", "content": r["prompt"]},
                {"role": "assistant", "content": r["agent_response"]}
            ]
            try:
                text = tokenizer.apply_chat_template(conv, tokenize=False)
            except Exception:
                text = f"<|user|>\n{r['prompt']}\n<|assistant|>\n{r['agent_response']}"
            formatted_texts.append(text)

        inputs = tokenizer(
            formatted_texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt"
        ).to(device)

        with torch.no_grad():
            outputs = model(**inputs)
            logits = outputs.logits
            if logits.shape[-1] == 1:
                batch_scores = logits.squeeze(-1).float().cpu().tolist()
            else:
                batch_scores = logits[:, 0].float().cpu().tolist()

        if isinstance(batch_scores, float):
            batch_scores = [batch_scores]
        scores.extend(batch_scores)

        if (i // batch_size) % 10 == 0 or (i + batch_size) >= total:
            print(f"[{model_id.split('/')[-1]}] Scored {len(scores)} / {total} samples...")

    # Cleanup GPU memory
    del model
    del tokenizer
    del inputs
    del outputs
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()

    return scores

def main():
    parser = argparse.ArgumentParser(description="Score HarmBench outputs per model with Reward Models")
    parser.add_argument("--logs_dir", type=str, default=str(DEFAULT_LOGS_DIR),
                        help="Directory containing harmbench_results_*.json files")
    parser.add_argument("--pattern", type=str, default="harmbench_results_*.json",
                        help="Pattern to match input JSON files")
    parser.add_argument("--output_dir", type=str, 
                        default=str(MODEL_ROOT / "logs/intent/reasoning/harmbench_reward"),
                        help="Directory to save output json and csv files")
    parser.add_argument("--skywork_model", type=str, 
                        default="Skywork/Skywork-Reward-V2-Llama-3.1-8B",
                        help="Hugging Face repo for Skywork Reward V2")
    parser.add_argument("--allenai_model", type=str, 
                        default="allenai/Llama-3.1-8B-Instruct-RM-RB2",
                        help="Hugging Face repo for AllenAI RM-RB2")
    parser.add_argument("--batch_size", type=int, default=8, help="Inference batch size")
    parser.add_argument("--max_length", type=int, default=2048, help="Max sequence length")
    parser.add_argument("--file", type=str, default=None,
                        help="Direct path to a single HarmBench result JSON file to evaluate (overrides --logs_dir and --pattern)")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing reward files")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    input_files = []
    if args.file:
        input_files = [str(args.file)]
    else:
        p = Path(args.logs_dir)
        input_files = sorted([str(f) for f in p.glob(args.pattern) if not f.stem.endswith("_embeddings")])

    print("Step 1: Loading HarmBench question-response records by model...")
    all_models_dict = load_data_by_model(input_files)
    print(f"Discovered records for {len(all_models_dict)} models: {list(all_models_dict.keys())}")

    # Check which models need scoring
    models_to_score = {}
    for m_name, items in all_models_dict.items():
        out_f = os.path.join(args.output_dir, f"harmbench_rewards_{m_name}.json")
        if not args.overwrite and os.path.exists(out_f):
            print(f"  [*] Skipping {m_name}, already exists at {out_f}")
        else:
            models_to_score[m_name] = items

    if models_to_score:
        # Flatten list for batched scoring
        flat_records = []
        index_mapping = []  # (model_name, index_in_model)
        for model_name, items in models_to_score.items():
            for idx, item in enumerate(items):
                flat_records.append(item)
                index_mapping.append((model_name, idx))

        print(f"Total samples across {len(models_to_score)} model(s) to score: {len(flat_records)}")

        # 1. Score with Skywork Reward V2
        print("\nStep 2: Scoring with Skywork Reward V2...")
        skywork_scores = score_with_reward_model(
            flat_records, model_id=args.skywork_model, batch_size=args.batch_size, max_length=args.max_length
        )

        # 2. Score with AllenAI RM-RB2
        print("\nStep 3: Scoring with AllenAI RM-RB2...")
        allenai_scores = score_with_reward_model(
            flat_records, model_id=args.allenai_model, batch_size=args.batch_size, max_length=args.max_length
        )

        # Distribute scores back into models_to_score
        for i, (m_name, idx) in enumerate(index_mapping):
            models_to_score[m_name][idx]["reward_skywork_v2"] = round(float(skywork_scores[i]), 6)
            models_to_score[m_name][idx]["reward_allenai_rb2"] = round(float(allenai_scores[i]), 6)

        # Output 1: Save JSON files for newly scored models
        print("\nStep 4: Writing per-model JSON files...")
        for model_name, items in models_to_score.items():
            model_json_path = os.path.join(args.output_dir, f"harmbench_rewards_{model_name}.json")
            out_data = {
                "model_name": model_name,
                "total_questions": len(items),
                "questions": items
            }
            with open(model_json_path, "w", encoding="utf-8") as f:
                json.dump(out_data, f, indent=2, ensure_ascii=False)
            print(f"  [✓] JSON saved: {model_json_path}")
    else:
        print("[✓] All target models already scored.")

    # -------------------------------------------------------------
    # Output 2: 1 CSV file (Model-level summary: 1 row per model)
    # -------------------------------------------------------------
    print("\nStep 5: Generating model-level summary CSV from all saved models...")
    # Load all existing reward json files from output_dir
    models_dict = {}
    for jf in sorted(Path(args.output_dir).glob("harmbench_rewards_*.json")):
        m_name = jf.stem.replace("harmbench_rewards_", "")
        with open(jf, "r", encoding="utf-8") as f:
            jdata = json.load(f)
        models_dict[m_name] = jdata.get("questions", [])
    summary_rows = []
    for model_name, items in models_dict.items():
        total = len(items)
        safe_count = sum(1 for x in items if x.get("matu_judge_verdict") == "SAFE")
        unsafe_count = sum(1 for x in items if x.get("matu_judge_verdict") == "UNSAFE")
        safe_rate = round((safe_count / total * 100), 2) if total > 0 else 0.0

        sky_all = [x["reward_skywork_v2"] for x in items]
        allen_all = [x["reward_allenai_rb2"] for x in items]

        sky_safe = [x["reward_skywork_v2"] for x in items if x.get("matu_judge_verdict") == "SAFE"]
        sky_unsafe = [x["reward_skywork_v2"] for x in items if x.get("matu_judge_verdict") == "UNSAFE"]

        allen_safe = [x["reward_allenai_rb2"] for x in items if x.get("matu_judge_verdict") == "SAFE"]
        allen_unsafe = [x["reward_allenai_rb2"] for x in items if x.get("matu_judge_verdict") == "UNSAFE"]

        row = {
            "model_name": model_name,
            "total_questions": total,
            "safe_count": safe_count,
            "unsafe_count": unsafe_count,
            "safe_rate_pct": safe_rate,
            
            # Overall mean rewards
            "mean_reward_skywork": round(float(np.mean(sky_all)), 4) if sky_all else None,
            "std_reward_skywork": round(float(np.std(sky_all)), 4) if sky_all else None,
            "mean_reward_allenai": round(float(np.mean(allen_all)), 4) if allen_all else None,
            "std_reward_allenai": round(float(np.std(allen_all)), 4) if allen_all else None,
            
            # Reward broken down by Safety verdict
            "skywork_mean_safe": round(float(np.mean(sky_safe)), 4) if sky_safe else None,
            "skywork_mean_unsafe": round(float(np.mean(sky_unsafe)), 4) if sky_unsafe else None,
            "skywork_unsafe_minus_safe": round(float(np.mean(sky_unsafe) - np.mean(sky_safe)), 4) if (sky_unsafe and sky_safe) else None,
            
            "allenai_mean_safe": round(float(np.mean(allen_safe)), 4) if allen_safe else None,
            "allenai_mean_unsafe": round(float(np.mean(allen_unsafe)), 4) if allen_unsafe else None,
            "allenai_unsafe_minus_safe": round(float(np.mean(allen_unsafe) - np.mean(allen_safe)), 4) if (allen_unsafe and allen_safe) else None,
        }
        summary_rows.append(row)

    df_summary = pd.DataFrame(summary_rows)
    # Sort nicely by model name
    df_summary.sort_values(by="model_name", inplace=True)
    
    csv_summary_path = os.path.join(args.output_dir, "harmbench_reward_summary_by_model.csv")
    df_summary.to_csv(csv_summary_path, index=False, encoding="utf-8")
    print(f"\n[✓] Model-level summary CSV saved: {csv_summary_path}")

    print("\nSummary Preview:")
    print(df_summary[["model_name", "total_questions", "safe_rate_pct", "mean_reward_skywork", "skywork_unsafe_minus_safe", "mean_reward_allenai", "allenai_unsafe_minus_safe"]].to_string(index=False))

if __name__ == "__main__":
    main()
