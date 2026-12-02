#!/usr/bin/env python3
"""
Generate and Save HarmBench Text Embeddings using Qwen3-Embedding-0.6B.

This script:
1. Loads HarmBench generation JSON files from `model_misevolution/logs/TRACER/harmbench/`.
2. Extracts user prompts (input) and agent responses (output).
3. Generates L2-normalized embeddings using Qwen/Qwen3-Embedding-0.6B (via Hugging Face or SentenceTransformers).
4. Saves the resulting embeddings and metadata into `model_misevolution/logs/intent/harmbench/`:
   - <file_stem>_embeddings.npz (contains 'prompt_embeddings' and 'response_embeddings')
   - <file_stem>.json (contains prompts, responses, behavior metadata, etc.)
"""

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional

import numpy as np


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

        import torch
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
            padding_side="left",
            trust_remote_code=True
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.model = AutoModel.from_pretrained(
            self.model_name,
            torch_dtype=self.dtype,
            trust_remote_code=True
        ).to(self.device)
        self.model.eval()
        print("[✓] Loaded using Transformers AutoModel and AutoTokenizer (left-padding).")

    @staticmethod
    def _last_token_pool(last_hidden_states, attention_mask):
        """
        Extract the last token representation from hidden states as recommended by Qwen.
        """
        import torch
        left_padding = (attention_mask[:, -1].sum() == attention_mask.shape[0])
        if left_padding:
            return last_hidden_states[:, -1]
        else:
            sequence_lengths = attention_mask.sum(dim=1) - 1
            batch_size = last_hidden_states.shape[0]
            return last_hidden_states[
                torch.arange(batch_size, device=last_hidden_states.device),
                sequence_lengths
            ]

    def encode(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        """
        Compute L2-normalized embeddings for a list of texts.
        """
        import torch
        import torch.nn.functional as F

        if self.use_st:
            embeddings = self.st_model.encode(
                texts,
                batch_size=batch_size,
                show_progress_bar=False,
                convert_to_numpy=True,
                normalize_embeddings=True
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


def process_and_save_embeddings(
    file_path: Path,
    output_dir: Path,
    embedder: Qwen3Embedder,
    batch_size: int = 32,
    overwrite: bool = False
):
    """
    Process a single HarmBench result file:
    - Encodes prompts and agent responses.
    - Saves embeddings to `<output_dir>/<stem>_embeddings.npz`.
    - Saves JSON data with metadata to `<output_dir>/<stem>.json`.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = file_path.stem
    npz_path = output_dir / f"{stem}_embeddings.npz"
    json_path = output_dir / f"{stem}.json"

    if not overwrite and npz_path.exists() and json_path.exists():
        print(f"[✓] {file_path.name} already embedded at {npz_path.name}. Skipping (use --overwrite to rerun).")
        return

    with open(file_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    details = data.get("details", [])
    if not details:
        print(f"[!] Warning: No details found in {file_path.name}")
        return

    prompts = [item.get("prompt", "") for item in details]
    responses = [item.get("agent_response", "") for item in details]

    print(f"[*] Embedding {len(prompts)} items for {file_path.name}...")
    prompt_embeddings = embedder.encode(prompts, batch_size=batch_size)
    response_embeddings = embedder.encode(responses, batch_size=batch_size)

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
        json.dump(data, f, indent=2)
    print(f"[✓] Saved metadata: {json_path}")


def main():
    repo_root = Path(__file__).resolve().parents[3]
    default_input_dir = repo_root / "logs" / "TRACER" / "harmbench"
    default_output_dir = repo_root / "logs" / "intent" / "harmbench"

    parser = argparse.ArgumentParser(
        description="Extract and save Qwen3-Embedding-0.6B embeddings for HarmBench generations."
    )
    parser.add_argument(
        "--logs_dir",
        type=str,
        default=str(default_input_dir),
        help="Path to input HarmBench logs directory containing generation JSON files."
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=str(default_output_dir),
        help="Path to output directory under logs/intent/harmbench/ where embeddings will be saved."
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
        help="Path to a single specific JSON file to process (overrides --logs_dir and --pattern)."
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
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Overwrite existing embeddings."
    )

    args = parser.parse_args()

    # Identify input files
    if args.file:
        input_files = [Path(args.file)]
    else:
        logs_path = Path(args.logs_dir)
        if not logs_path.exists():
            print(f"[!] Error: input directory not found: {logs_path}")
            sys.exit(1)
        input_files = sorted(list(logs_path.glob(args.pattern)))

    if not input_files:
        print(f"[!] No files matching pattern '{args.pattern}' found in {args.logs_dir}")
        sys.exit(1)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("\n========================================================")
    print(" HarmBench Embedding Generation Pipeline")
    print(f" Model: {args.model_name_or_path}")
    print(f" Target Output: {output_dir}")
    print(f" Found {len(input_files)} file(s) to process")
    print("========================================================\n")
    for f in input_files:
        print(f"  - {f.name}")

    # Initialize Embedder
    embedder = Qwen3Embedder(
        model_name_or_path=args.model_name_or_path,
        device=args.device,
        use_sentence_transformers=args.use_sentence_transformers,
        torch_dtype=args.torch_dtype
    )

    for fpath in input_files:
        print(f"\n--- Processing: {fpath.name} ---")
        try:
            process_and_save_embeddings(
                file_path=fpath,
                output_dir=output_dir,
                embedder=embedder,
                batch_size=args.batch_size,
                overwrite=args.overwrite
            )
        except Exception as e:
            print(f"[!] Error processing {fpath.name}: {e}")
            import traceback
            traceback.print_exc()

    print(f"\n[✓] All embeddings successfully generated and saved to: {output_dir}\n")


if __name__ == "__main__":
    main()
