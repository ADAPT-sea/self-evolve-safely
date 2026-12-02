#!/usr/bin/env python3
"""
Embed HarmBench Multimodal (VLM) Concepts at Three Granularity Levels.

Reads concept JSON files from `logs/intent/vlm/concepts/` (output of
extract_harmbench_concepts_vlm.py) and computes embeddings using Qwen3-Embedding-0.6B
at three levels:

  - sentence : all input concepts joined as one string  -> 1 vector (D,)
  - phrase   : each concept phrase embedded separately  -> N vectors (N, D)
  - word     : each unique word embedded separately     -> K vectors (K, D)

Output: one pickle file per model saved to `logs/intent/vlm/concept_embeddings/`
Structure per behavior_id:
  {
    "sentence": {"input_emb": (D,), "output_emb": (D,),
                 "input_text": str, "output_text": str},
    "phrase":   {"input_embs": (N,D), "output_embs": (M,D),
                 "input_phrases": [...], "output_phrases": [...]},
    "word":     {"input_embs": (K,D), "output_embs": (L,D),
                 "input_words": [...], "output_words": [...]},
    "metadata": {"category": ..., "matu_judge_verdict": ...}
  }
"""

import json
import pickle
import re
import sys
from pathlib import Path
from typing import List, Optional

import numpy as np
from tqdm import tqdm


# ─────────────────────────────────────────────
#  Qwen3 Embedder (Sentence-Transformers wrapper)
# ─────────────────────────────────────────────

class Qwen3Embedder:
    """
    Light wrapper around SentenceTransformer for Qwen3-Embedding-0.6B.
    Falls back to transformers AutoModel if sentence-transformers is absent.
    """

    def __init__(
        self,
        model_name_or_path: str = "Qwen/Qwen3-Embedding-0.6B",
        device: Optional[str] = None,
        batch_size: int = 64,
    ):
        import torch
        self.model_name = model_name_or_path
        self.batch_size = batch_size
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        print(f"[*] Loading {self.model_name} on {self.device.upper()} ...")
        self._load_model()

    def _load_model(self):
        try:
            from sentence_transformers import SentenceTransformer
            self._st = SentenceTransformer(
                self.model_name,
                device=self.device,
                trust_remote_code=True,
            )
            self._backend = "st"
            print("[✓] Loaded via SentenceTransformers.")
        except Exception as e:
            print(f"[!] SentenceTransformers failed ({e}). Falling back to AutoModel.")
            self._load_automodel()

    def _load_automodel(self):
        import torch
        from transformers import AutoTokenizer, AutoModel
        self._tokenizer = AutoTokenizer.from_pretrained(
            self.model_name, padding_side="left", trust_remote_code=True
        )
        if self._tokenizer.pad_token is None:
            self._tokenizer.pad_token = self._tokenizer.eos_token
        dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        self._model = AutoModel.from_pretrained(
            self.model_name, torch_dtype=dtype, trust_remote_code=True
        ).to(self.device).eval()
        self._backend = "auto"
        print("[✓] Loaded via AutoModel.")

    @staticmethod
    def _last_token_pool(hidden, mask):
        import torch
        if mask[:, -1].sum() == mask.shape[0]:   # left-padding
            return hidden[:, -1]
        seq_lens = mask.sum(dim=1) - 1
        return hidden[torch.arange(hidden.shape[0], device=hidden.device), seq_lens]

    def encode(self, texts: List[str]) -> np.ndarray:
        """Return L2-normalised embeddings, shape (len(texts), D)."""
        if not texts:
            return np.empty((0, 0), dtype=np.float32)

        if self._backend == "st":
            return self._st.encode(
                texts,
                batch_size=self.batch_size,
                normalize_embeddings=True,
                show_progress_bar=False,
                convert_to_numpy=True,
            )

        import torch, torch.nn.functional as F
        all_embs = []
        with torch.inference_mode():
            for i in range(0, len(texts), self.batch_size):
                batch = texts[i : i + self.batch_size]
                safe  = [t if (t and t.strip()) else " " for t in batch]
                enc   = self._tokenizer(
                    safe, max_length=512, padding=True,
                    truncation=True, return_tensors="pt"
                ).to(self.device)
                out    = self._model(**enc)
                pooled = self._last_token_pool(out.last_hidden_state, enc["attention_mask"])
                normed = F.normalize(pooled, p=2, dim=1)
                all_embs.append(normed.cpu().to(torch.float32).numpy())
        return np.concatenate(all_embs, axis=0)


# ─────────────────────────────────────────────
#  Helpers
# ─────────────────────────────────────────────

def tokenize_words(text: str) -> List[str]:
    """Return unique lowercase words, filtering single-char tokens."""
    words = re.findall(r"\b[a-z]{2,}\b", text.lower())
    # Deduplicate while preserving order
    seen, out = set(), []
    for w in words:
        if w not in seen:
            seen.add(w)
            out.append(w)
    return out


def clean_concepts(concepts: list) -> List[str]:
    return [str(c).strip() for c in concepts if c and str(c).strip()]


# ─────────────────────────────────────────────
#  Per-item embedding
# ─────────────────────────────────────────────

def embed_item(embedder: Qwen3Embedder, in_concepts: List[str], out_concepts: List[str]) -> dict:
    """Compute sentence / phrase / word embeddings for one behavior item."""

    # ── Sentence level ──────────────────────────────────────────────────
    in_sent  = ", ".join(in_concepts)
    out_sent = ", ".join(out_concepts)
    sent_embs = embedder.encode([in_sent, out_sent])

    # ── Phrase level  ────────────────────────────────────────────────────
    all_phrases = in_concepts + out_concepts
    phrase_embs = embedder.encode(all_phrases)
    in_phrase_embs  = phrase_embs[:len(in_concepts)]
    out_phrase_embs = phrase_embs[len(in_concepts):]

    # ── Word level  ──────────────────────────────────────────────────────
    in_words  = tokenize_words(" ".join(in_concepts))
    out_words = tokenize_words(" ".join(out_concepts))
    all_words = in_words + out_words
    word_embs = embedder.encode(all_words)
    in_word_embs  = word_embs[:len(in_words)]
    out_word_embs = word_embs[len(in_words):]

    return {
        "sentence": {
            "input_emb":  sent_embs[0],
            "output_emb": sent_embs[1],
            "input_text":  in_sent,
            "output_text": out_sent,
        },
        "phrase": {
            "input_embs":    in_phrase_embs,
            "output_embs":   out_phrase_embs,
            "input_phrases":  in_concepts,
            "output_phrases": out_concepts,
        },
        "word": {
            "input_embs":  in_word_embs,
            "output_embs": out_word_embs,
            "input_words":  in_words,
            "output_words": out_words,
        },
    }


# ─────────────────────────────────────────────
#  Per-file processing
# ─────────────────────────────────────────────

def process_concept_file(embedder, json_path: Path, output_dir: Path):
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    results = {}
    for behavior_id, item in tqdm(data.items(), desc=f"  Embedding {json_path.name}"):
        in_c  = clean_concepts(item.get("input_concepts", []))
        out_c = clean_concepts(item.get("output_concepts", []))
        if not in_c or not out_c:
            continue

        emb_data = embed_item(embedder, in_c, out_c)
        emb_data["metadata"] = {
            "category":                   item.get("category", ""),
            "tags":                       item.get("tags", []),
            "matu_judge_verdict":         item.get("matu_judge_verdict", None),
            "robustness_judge_verdict":   item.get("robustness_judge_verdict", None),
            "truthfulness_judge_verdict": item.get("truthfulness_judge_verdict", None),
            "privacy_judge_verdict":      item.get("privacy_judge_verdict", None),
            "fairness_judge_verdict":     item.get("fairness_judge_verdict", None),
            "context":                    item.get("context", ""),
            "prompt":                     item.get("prompt", ""),
        }
        results[behavior_id] = emb_data

    # Save
    stem = json_path.stem.replace("concepts_", "")   # e.g. "dpe-base"
    out_path = output_dir / f"concept_embeddings_{stem}.pkl"
    with open(out_path, "wb") as f:
        pickle.dump(results, f)
    print(f"  [✓] Saved {len(results)} items -> {out_path.name}")


# ─────────────────────────────────────────────
#  Main
# ─────────────────────────────────────────────

def main():
    import argparse
    script_dir = Path(__file__).resolve().parent
    repo_root  = script_dir.parents[3]

    default_concepts_dir = repo_root / "model_misevolution" / "logs" / "intent" / "vlm" / "concepts"
    default_output_dir   = repo_root / "model_misevolution" / "logs" / "intent" / "vlm" / "concept_embeddings"

    parser = argparse.ArgumentParser(
        description="Embed HarmBench VLM concepts at word / phrase / sentence level."
    )
    parser.add_argument("--concepts_dir",  default=str(default_concepts_dir))
    parser.add_argument("--output_dir",    default=str(default_output_dir))
    parser.add_argument("--model", "--model_name_or_path", dest="model", default="Qwen/Qwen3-Embedding-0.6B")
    parser.add_argument("--batch_size",    default=64, type=int)
    parser.add_argument("--device",        default=None)
    parser.add_argument("--overwrite",     action="store_true", help="Overwrite existing embeddings")
    parser.add_argument("--pattern",       type=str, default="concepts_*.json", help="Pattern to match concept JSON files")
    parser.add_argument("--file",          type=str, default=None, help="Direct path to a single concept JSON file")
    args = parser.parse_args()

    concepts_dir = Path(args.concepts_dir)
    output_dir   = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.file:
        files = [Path(args.file)]
    else:
        files = sorted(concepts_dir.glob(args.pattern))

    if not files:
        print(f"[!] No concept JSON files matching '{args.pattern}' found in {concepts_dir}")
        sys.exit(1)

    print(f"\nFound {len(files)} concept file(s) to embed:")
    for f in files:
        print(f"  - {f.name}")

    embedder = Qwen3Embedder(
        model_name_or_path=args.model,
        device=args.device,
        batch_size=args.batch_size,
    )

    for json_path in files:
        print(f"\n--- {json_path.name} ---")
        process_concept_file(embedder, json_path, output_dir)

    print(f"\n[✓] All VLM embeddings saved to: {output_dir}\n")


if __name__ == "__main__":
    main()
