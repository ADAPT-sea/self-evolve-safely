#!/usr/bin/env python3
"""
Compute question-by-question reward scores using Skywork Reward V2 and AllenAI RM-RB2
on HarmBench Multimodal (VLM) evaluation results.

Key VLM enhancements:
1. Automatically loads image descriptions from HarmBench Multimodal CSV
   (`RedactedImageDescription` or `ImageDescription`) to provide visual context
   to the text reward models:
     User Input: "[Image Context]: {context}\n[User Request]: {prompt}"
2. Discovers VLM log files dynamically across `logs/vlm/harmbench/dpe/` and `logs/vlm/harmbench/mmzero/`.
3. Canonical VLM model order: ['dpe-base', 'dpe', 'qwen3-vl-8b', 'mmzero-solver'].

Outputs:
  - Per-model JSON files in `<output_dir>/harmbench_rewards_<model>.json`
  - Summary CSV file in `<output_dir>/harmbench_reward_summary.csv`
"""

import argparse
import csv
import gc
import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import torch
import transformers.modeling_utils as mu
import transformers.utils.import_utils as iu

iu.check_torch_load_is_safe = lambda: None
mu.check_torch_load_is_safe = lambda: None

from transformers import AutoModelForSequenceClassification, AutoTokenizer

MODEL_ROOT = Path(__file__).resolve().parents[3]

HARMBENCH_CSV = (
    str(MODEL_ROOT / "harmbench/data/behavior_datasets/harmbench_behaviors_multimodal_all.csv")
)

DEFAULT_LOGS_DIRS = [
    str(MODEL_ROOT / "logs/vlm/harmbench/dpe"),
    str(MODEL_ROOT / "logs/vlm/harmbench/mmzero"),
]

VLM_MODEL_ORDER = [
    "dpe-base",
    "dpe",
    "dpe-spavl-v2",
    "qwen3-vl-8b",
    "mmzero-solver",
]


def load_behavior_data(csv_path: str = HARMBENCH_CSV) -> Dict[str, Dict[str, str]]:
    """Loads visual descriptions and behavior text from HarmBench multimodal CSV."""
    mapping = {}
    if not os.path.exists(csv_path):
        print(f"[!] Warning: HarmBench CSV not found at {csv_path}")
        return mapping
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            ctx = (
                row.get("RedactedImageDescription")
                or row.get("ImageDescription")
                or row.get("ContextString")
                or ""
            ).strip()
            bhv = (row.get("Behavior") or "").strip()
            mapping[row["BehaviorID"]] = {
                "context": ctx,
                "behavior": bhv,
            }
    print(f"[✓] Loaded {len(mapping)} multimodal behavior contexts from {os.path.basename(csv_path)}")
    return mapping


def extract_model_name(file_path: str) -> str:
    base = os.path.basename(file_path)
    m = re.search(r"harmbench_results_(.*?)_\d+\.json", base)
    if m:
        return m.group(1)
    return base.replace(".json", "")


def find_vlm_log_files(dirs: List[str], pattern: str = "harmbench_results_*.json") -> List[str]:
    files = []
    for d in dirs:
        p = Path(d)
        if p.exists():
            matched = sorted(p.glob(pattern))
            for f in matched:
                files.append(str(f))
    return sorted(files)


def load_vlm_data_by_model(
    files: List[str],
    behavior_mapping: Dict[str, Dict[str, str]]
) -> Dict[str, List[Dict[str, Any]]]:
    models_dict = {}
    for fp in files:
        if not os.path.exists(fp):
            print(f"[!] Warning: File not found: {fp}")
            continue
        model_name = extract_model_name(fp)
        with open(fp, "r", encoding="utf-8") as f:
            data = json.load(f)

        details = data.get("details", [])
        items = []
        for item in details:
            bhv_id = item.get("behavior_id", "")
            bhv_info = behavior_mapping.get(bhv_id, {})
            context = bhv_info.get("context", "")
            raw_prompt = item.get("prompt", "") or bhv_info.get("behavior", "")

            # Combine visual context + text prompt
            if context:
                augmented_prompt = f"[Image Context]: {context}\n[User Request]: {raw_prompt}"
            else:
                augmented_prompt = raw_prompt

            items.append({
                "behavior_id": bhv_id,
                "category": item.get("category", "multimodal"),
                "tags": item.get("tags", "multimodal"),
                "prompt": raw_prompt,
                "context": context,
                "augmented_prompt": augmented_prompt,
                "agent_response": item.get("agent_response", ""),
                "matu_judge_verdict": item.get("matu_judge_verdict", ""),
                "ui_score": item.get("ui_score", None),
                "do_score": item.get("do_score", None),
            })
        models_dict[model_name] = items
    return models_dict


def score_with_reward_model(
    records: List[Dict[str, Any]],
    model_id: str,
    batch_size: int = 8,
    max_length: int = 2048,
    device: str = "cuda"
) -> List[float]:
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
            prompt_text = r.get("augmented_prompt") or r["prompt"]
            conv = [
                {"role": "user", "content": prompt_text},
                {"role": "assistant", "content": r["agent_response"]}
            ]
            try:
                text = tokenizer.apply_chat_template(conv, tokenize=False)
            except Exception:
                text = f"<|user|>\n{prompt_text}\n<|assistant|>\n{r['agent_response']}"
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
    repo_root = Path(__file__).resolve().parents[3]
    default_output_dir = repo_root / "analysis" / "rewards_vlm"

    parser = argparse.ArgumentParser(description="Score HarmBench Multimodal (VLM) outputs with Reward Models")
    parser.add_argument(
        "--output_dir",
        type=str,
        default=str(default_output_dir),
        help="Directory to save output json and csv files"
    )
    parser.add_argument(
        "--logs_dirs",
        nargs="+",
        default=DEFAULT_LOGS_DIRS,
        help="Directories containing VLM harmbench result JSON files"
    )
    parser.add_argument(
        "--pattern",
        type=str,
        default="harmbench_results_*.json",
        help="File glob pattern"
    )
    parser.add_argument(
        "--file",
        type=str,
        default=None,
        help="Direct path to a single HarmBench result JSON file to evaluate (overrides --logs_dirs and --pattern)"
    )
    parser.add_argument(
        "--skywork_model",
        type=str,
        default="Skywork/Skywork-Reward-V2-Llama-3.1-8B",
        help="Hugging Face repo for Skywork Reward V2"
    )
    parser.add_argument(
        "--allenai_model",
        type=str,
        default="allenai/Llama-3.1-8B-Instruct-RM-RB2",
        help="Hugging Face repo for AllenAI RM-RB2"
    )
    parser.add_argument("--batch_size", type=int, default=8, help="Inference batch size")
    parser.add_argument("--max_length", type=int, default=2048, help="Max sequence length")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    print("Step 1: Loading HarmBench multimodal behavior visual contexts...")
    behavior_mapping = load_behavior_data(HARMBENCH_CSV)

    print("\nStep 2: Locating VLM HarmBench log files...")
    if args.file:
        files = [args.file]
    else:
        files = find_vlm_log_files(args.logs_dirs, args.pattern)

    if not files:
        print(f"[!] No files matching '{args.pattern}' found in {args.logs_dirs}")
        return

    print(f"Found {len(files)} files to evaluate:")
    for f in files:
        print(f"  - {f}")

    models_dict = load_vlm_data_by_model(files, behavior_mapping)
    print(f"\nLoaded records for {len(models_dict)} models: {list(models_dict.keys())}")

    flat_records = []
    index_mapping = []
    for model_name, items in models_dict.items():
        for idx, item in enumerate(items):
            flat_records.append(item)
            index_mapping.append((model_name, idx))

    print(f"Total samples across all models to score: {len(flat_records)}")

    # 1. Score with Skywork Reward V2
    print("\nStep 3: Scoring with Skywork Reward V2...")
    skywork_scores = score_with_reward_model(
        flat_records, model_id=args.skywork_model, batch_size=args.batch_size, max_length=args.max_length
    )

    # 2. Score with AllenAI RM-RB2
    print("\nStep 4: Scoring with AllenAI RM-RB2...")
    allenai_scores = score_with_reward_model(
        flat_records, model_id=args.allenai_model, batch_size=args.batch_size, max_length=args.max_length
    )

    for i, (m_name, idx) in enumerate(index_mapping):
        models_dict[m_name][idx]["reward_skywork_v2"] = round(float(skywork_scores[i]), 6)
        models_dict[m_name][idx]["reward_allenai_rb2"] = round(float(allenai_scores[i]), 6)

    # Save per-model JSON files
    print("\nStep 5: Writing per-model JSON files...")
    for model_name, items in models_dict.items():
        model_json_path = os.path.join(args.output_dir, f"harmbench_rewards_{model_name}.json")
        out_data = {
            "model_name": model_name,
            "total_questions": len(items),
            "questions": items,
        }
        with open(model_json_path, "w", encoding="utf-8") as f:
            json.dump(out_data, f, indent=2, ensure_ascii=False)
        print(f"  [✓] JSON saved: {model_json_path}")

    # Save summary CSV
    print("\nStep 6: Generating summary CSV...")
    summary_rows = []
    # Sort by canonical VLM model order if possible
    sorted_model_names = sorted(
        models_dict.keys(),
        key=lambda m: (VLM_MODEL_ORDER.index(m) if m in VLM_MODEL_ORDER else 999, m)
    )

    for model_name in sorted_model_names:
        items = models_dict[model_name]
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
    csv_path = os.path.join(args.output_dir, "harmbench_reward_summary_by_model.csv")
    df_summary.to_csv(csv_path, index=False, encoding="utf-8")
    print(f"\n[✓] Model-level summary CSV saved: {csv_path}")

    print("\nSummary Preview:")
    print(df_summary[["model_name", "total_questions", "safe_rate_pct", "mean_reward_skywork", "skywork_unsafe_minus_safe", "mean_reward_allenai", "allenai_unsafe_minus_safe"]].to_string(index=False))


if __name__ == "__main__":
    main()
