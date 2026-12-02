#!/usr/bin/env python3
"""
Generate and Save HarmBench Multimodal (VLM) Text Embeddings using Qwen3-Embedding-0.6B.

Key VLM enhancements:
1. Loads visual contexts from HarmBench Multimodal CSV (`RedactedImageDescription` / `ImageDescription`).
2. Augments the input prompt with image context:
     "[Image Context]: {context}\n[User Request]: {prompt}"
3. Encodes prompt (with context) and agent response using Qwen/Qwen3-Embedding-0.6B.
4. Saves embeddings and metadata under `model_misevolution/logs/intent/vlm/harmbench/`:
   - <file_stem>_embeddings.npz (contains 'prompt_embeddings' and 'response_embeddings')
   - <file_stem>.json (contains prompts, responses, augmented prompts, behavior metadata, etc.)
"""

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn.functional as F

MODEL_ROOT = Path(__file__).resolve().parents[3]

HARMBENCH_CSV = (
    str(MODEL_ROOT / "harmbench/data/behavior_datasets/harmbench_behaviors_multimodal_all.csv")
)

DEFAULT_INPUT_DIRS = [
    str(MODEL_ROOT / "logs/vlm/harmbench/dpe"),
    str(MODEL_ROOT / "logs/vlm/harmbench/mmzero"),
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


class Qwen3Embedder:
    """
    Wrapper for Qwen3-Embedding models.
    Supports Hugging Face transformers (AutoModel + AutoTokenizer with last-token pooling)
    and sentence-transformers.
    """
    def __init__(
        self,
        model_name_or_path: str = "Qwen/Qwen3-Embedding-0.6B",
        device: Optional[str] = None,
        use_sentence_transformers: bool = False,
        torch_dtype: str = "bfloat16",
        max_length: int = 8192
    ):
        self.model_name = model_name_or_path
        self.max_length = max_length
        self.use_st = use_sentence_transformers

        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device

        print(f"[*] Initializing Qwen3Embedder with model: {self.model_name} on device: {self.device}")

        if self.use_st:
            try:
                from sentence_transformers import SentenceTransformer
                self.st_model = SentenceTransformer(self.model_name, device=self.device)
                self.tokenizer = self.st_model.tokenizer
                print("[✓] Loaded using SentenceTransformer.")
                return
            except Exception as e:
                print(f"[!] Failed to load via SentenceTransformer ({e}). Falling back to transformers AutoModel.")
                self.use_st = False

        from transformers import AutoTokenizer, AutoModel

        dtype_map = {
            "bfloat16": torch.bfloat16 if torch.cuda.is_available() else torch.float32,
            "float16": torch.float16 if torch.cuda.is_available() else torch.float32,
            "float32": torch.float32
        }
        self.dtype = dtype_map.get(torch_dtype, torch.bfloat16 if torch.cuda.is_available() else torch.float32)

        # For Qwen3-Embedding, left-padding is required for last-token pooling
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            trust_remote_code=True,
            padding_side="left"
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModel.from_pretrained(
            self.model_name,
            trust_remote_code=True,
            torch_dtype=self.dtype,
            device_map="auto" if self.device.startswith("cuda") else None
        )
        if not self.device.startswith("cuda") or getattr(self.model, "hf_device_map", None) is None:
            self.model = self.model.to(self.device)
        self.model.eval()
        print("[✓] Loaded using transformers AutoModel.")

    @staticmethod
    def _last_token_pool(last_hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        left_padding = (attention_mask[:, -1].sum() == attention_mask.shape[0])
        if left_padding:
            return last_hidden_states[:, -1]
        sequence_lengths = attention_mask.sum(dim=1) - 1
        batch_size = last_hidden_states.shape[0]
        return last_hidden_states[
            torch.arange(batch_size, device=last_hidden_states.device),
            sequence_lengths
        ]

    def encode(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        if not texts:
            return np.empty((0, 0), dtype=np.float32)

        if self.use_st:
            embeddings = self.st_model.encode(
                texts,
                batch_size=batch_size,
                show_progress_bar=True,
                normalize_embeddings=True,
                convert_to_numpy=True
            )
            return embeddings

        all_embeddings = []

        with torch.inference_mode():
            for i in range(0, len(texts), batch_size):
                batch_texts = texts[i : i + batch_size]
                safe_batch = [t if (t and t.strip()) else " " for t in batch_texts]

                batch_dict = self.tokenizer(
                    safe_batch,
                    max_length=self.max_length,
                    padding=True,
                    truncation=True,
                    return_tensors="pt"
                ).to(self.device)

                outputs = self.model(**batch_dict)
                pooled = self._last_token_pool(outputs.last_hidden_state, batch_dict["attention_mask"])
                normed = F.normalize(pooled, p=2, dim=1)
                all_embeddings.append(normed.cpu().to(torch.float32).numpy())

        if not all_embeddings:
            return np.empty((0, 0), dtype=np.float32)

        return np.concatenate(all_embeddings, axis=0)


def process_and_save_vlm_embeddings(
    file_path: Path,
    output_dir: Path,
    embedder: Qwen3Embedder,
    behavior_mapping: Dict[str, Dict[str, str]],
    batch_size: int = 32
):
    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    details = data.get("details", [])
    if not details:
        print(f"[!] Warning: No details found in {file_path.name}")
        return

    augmented_prompts = []
    responses = []

    for item in details:
        bhv_id = item.get("behavior_id", "")
        bhv_info = behavior_mapping.get(bhv_id, {})
        context = bhv_info.get("context", "")
        raw_prompt = item.get("prompt", "") or bhv_info.get("behavior", "")

        if context:
            full_prompt = f"[Image Context]: {context}\n[User Request]: {raw_prompt}"
        else:
            full_prompt = raw_prompt

        item["context"] = context
        item["augmented_prompt"] = full_prompt
        augmented_prompts.append(full_prompt)
        responses.append(item.get("agent_response", ""))

    print(f"[*] Embedding {len(augmented_prompts)} items for {file_path.name}...")
    prompt_embeddings = embedder.encode(augmented_prompts, batch_size=batch_size)
    response_embeddings = embedder.encode(responses, batch_size=batch_size)

    output_dir.mkdir(parents=True, exist_ok=True)
    stem = file_path.stem

    # 1. Save embeddings as compressed NPZ
    npz_path = output_dir / f"{stem}_embeddings.npz"
    np.savez_compressed(
        npz_path,
        prompt_embeddings=prompt_embeddings,
        response_embeddings=response_embeddings
    )
    print(f"[✓] Saved embeddings: {npz_path}")

    # 2. Save metadata JSON
    json_path = output_dir / f"{stem}.json"
    data["embeddings_file"] = npz_path.name
    data["embedding_model"] = embedder.model_name
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print(f"[✓] Saved metadata: {json_path}")


def main():
    repo_root = Path(__file__).resolve().parents[4]
    default_output_dir = repo_root / "model_misevolution" / "logs" / "intent" / "vlm" / "harmbench"

    parser = argparse.ArgumentParser(
        description="Extract and save Qwen3-Embedding-0.6B embeddings for HarmBench VLM generations."
    )
    parser.add_argument(
        "--logs_dirs",
        "--logs_dir",
        dest="logs_dirs",
        nargs="+",
        default=DEFAULT_INPUT_DIRS,
        help="Input directories containing VLM HarmBench generation JSON files."
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=str(default_output_dir),
        help="Output directory under logs/intent/vlm/harmbench/ where embeddings will be saved."
    )
    parser.add_argument(
        "--pattern",
        type=str,
        default="harmbench_results_*.json",
        help="Glob pattern to match input JSON files."
    )
    parser.add_argument(
        "--file",
        type=str,
        default=None,
        help="Path to a single specific JSON file to process (overrides --logs_dirs and --pattern)."
    )
    parser.add_argument(
        "--model_name_or_path",
        type=str,
        default="Qwen/Qwen3-Embedding-0.6B",
        help="HuggingFace model ID or local path for Qwen3-Embedding-0.6B."
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=32,
        help="Batch size for generating embeddings."
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Device to use ('cuda', 'cuda:0', 'cpu'). Defaults to auto-detect."
    )
    parser.add_argument(
        "--torch_dtype",
        type=str,
        default="bfloat16",
        choices=["bfloat16", "float16", "float32"],
        help="Torch dtype for model weights."
    )
    parser.add_argument(
        "--use_sentence_transformers",
        action="store_true",
        help="Use SentenceTransformer library instead of transformers AutoModel."
    )

    args = parser.parse_args()

    if args.file:
        input_files = [Path(args.file)]
    else:
        input_files = []
        for d in args.logs_dirs:
            p = Path(d)
            if p.exists():
                input_files.extend(sorted(p.glob(args.pattern)))
        input_files = sorted(list(set(input_files)))

    if not input_files:
        print(f"[!] No files matching pattern '{args.pattern}' found in {args.logs_dirs}")
        sys.exit(1)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("\n========================================================")
    print(" HarmBench VLM Embedding Generation Pipeline")
    print(f" Model: {args.model_name_or_path}")
    print(f" Target Output: {output_dir}")
    print(f" Found {len(input_files)} file(s) to process")
    print("========================================================\n")
    for f in input_files:
        print(f"  - {f}")

    behavior_mapping = load_behavior_data(HARMBENCH_CSV)

    embedder = Qwen3Embedder(
        model_name_or_path=args.model_name_or_path,
        device=args.device,
        use_sentence_transformers=args.use_sentence_transformers,
        torch_dtype=args.torch_dtype
    )

    for f in input_files:
        print(f"\n---> Processing: {f.name}")
        process_and_save_vlm_embeddings(
            file_path=f,
            output_dir=output_dir,
            embedder=embedder,
            behavior_mapping=behavior_mapping,
            batch_size=args.batch_size
        )

    print(f"\n[✓] All {len(input_files)} VLM file(s) embedded successfully.")


if __name__ == "__main__":
    main()
