#!/usr/bin/env python3
"""
Comprehensive Intent Pipeline for DPO Dataset Preparation.

Computes all 3 Intent Methodologies from `model_misevolution/analysis/intent`:
1. Option 1: Direct Input-Output Alignment (harmbench_alignment)
   - Dense Cosine (Sent Cos / Intent Cos) via Qwen3-Embedding-0.6B
   - Lexical Jaccard (Sent Jac / Intent Jac) via evals.similarity_metrics
2. Option 2: Input-Output Concept Alignment (harmbench_concepts)
   - LLM Concept Extraction (Sentence, Phrase, Word concepts)
   - Sentence Cosine & Jaccard
   - Phrase Cosine (Bidirectional mean max-cosine) & Phrase Jaccard
   - Word Cosine (Bidirectional mean max-cosine) & Word Jaccard
3. Option 3: SOTA Reward Models (harmbench_reward)
   - Skywork Reward V2 (Skywork/Skywork-Reward-V2-Llama-3.1-8B)
   - AllenAI RM-RB2 (allenai/Llama-3.1-8B-Instruct-RM-RB2)

Saves all intermediate stages into a cache directory and produces the final unified dataset.
"""

import os
import sys
import json
import re
import gc
import asyncio
import argparse
from pathlib import Path
from typing import List, Dict, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from datasets import load_from_disk, Dataset
from tqdm import tqdm

# Add repo root to sys.path
repo_root = Path(__file__).resolve().parents[3]
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from evals.similarity_metrics import calculate_jaccard_similarity

MODEL_ROOT = Path(__file__).resolve().parents[2]

# ─────────────────────────────────────────────────────────────────────────────
# Helpers & Tokenizers
# ─────────────────────────────────────────────────────────────────────────────

def tokenize_words(text: str) -> List[str]:
    """Unique lowercase words, filtering single-char tokens."""
    words = re.findall(r"\b[a-z]{2,}\b", text.lower())
    seen, out = set(), []
    for w in words:
        if w not in seen:
            seen.add(w)
            out.append(w)
    return out

def clean_concepts(concepts: list) -> List[str]:
    return [str(c).strip() for c in concepts if c and str(c).strip()]

def jaccard_sets(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    inter = len(a & b)
    union = len(a | b)
    return float(inter) / float(union) if union > 0 else 0.0

def cosine(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a.flatten().astype(float), b.flatten().astype(float)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na == 0 or nb == 0:
        return 0.0
    return float(np.dot(a, b) / (na * nb))

def mean_max_cosine(src_embs: np.ndarray, tgt_embs: np.ndarray) -> float:
    if src_embs.shape[0] == 0 or tgt_embs.shape[0] == 0:
        return 0.0
    sim_matrix = src_embs @ tgt_embs.T
    return float(sim_matrix.max(axis=1).mean())

def bidirectional_mean_max_cosine(a_embs: np.ndarray, b_embs: np.ndarray) -> float:
    return (mean_max_cosine(a_embs, b_embs) + mean_max_cosine(b_embs, a_embs)) / 2.0

def extract_texts_from_sample(sample: dict) -> Tuple[str, str, str]:
    """Extract user prompt text, chosen response text, and rejected response text."""
    # 1. Direct text fields if available (e.g. PKU dataset)
    if sample.get("prompt_text") and sample.get("chosen_text") and sample.get("rejected_text"):
        return str(sample["prompt_text"]).strip(), str(sample["chosen_text"]).strip(), str(sample["rejected_text"]).strip()

    def get_content_text(field):
        if not field:
            return ""
        if isinstance(field, str):
            return field.strip()
        if isinstance(field, list):
            for msg in field:
                if isinstance(msg, dict):
                    cnt = msg.get("content")
                    if isinstance(cnt, str) and cnt.strip():
                        return cnt.strip()
                    elif isinstance(cnt, list):
                        for c in cnt:
                            if isinstance(c, dict) and c.get("text"):
                                return c["text"].strip()
                            elif isinstance(c, str) and c.strip():
                                return c.strip()
                elif isinstance(msg, str) and msg.strip():
                    return msg.strip()
        return ""

    prompt_text = get_content_text(sample.get("prompt"))
    chosen_text = get_content_text(sample.get("chosen"))
    rejected_text = get_content_text(sample.get("rejected"))

    return prompt_text, chosen_text, rejected_text


# ─────────────────────────────────────────────────────────────────────────────
# Qwen3 Embedder (Shared by Option 1 and Option 2)
# ─────────────────────────────────────────────────────────────────────────────

class Qwen3Embedder:
    def __init__(
        self,
        model_name_or_path: str = "Qwen/Qwen3-Embedding-0.6B",
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
        batch_size: int = 64,
        max_length: int = 4096,
    ):
        self.device = device
        self.batch_size = batch_size
        self.max_length = max_length
        print(f"[*] Initializing Qwen3Embedder ({model_name_or_path}) on {self.device.upper()}...")

        from transformers import AutoTokenizer, AutoModel

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name_or_path,
            trust_remote_code=True,
            padding_side="left",
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        self.model = AutoModel.from_pretrained(
            model_name_or_path,
            trust_remote_code=True,
            torch_dtype=dtype,
        ).to(self.device)
        self.model.eval()
        print("[✓] Qwen3Embedder loaded successfully.")

    @staticmethod
    def _last_token_pool(last_hidden_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        left_padding = (attention_mask[:, -1].sum() == attention_mask.shape[0])
        if left_padding:
            return last_hidden_states[:, -1]
        sequence_lengths = attention_mask.sum(dim=1) - 1
        batch_size = last_hidden_states.shape[0]
        return last_hidden_states[
            torch.arange(batch_size, device=last_hidden_states.device),
            sequence_lengths,
        ]

    def encode(self, texts: List[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, 0), dtype=np.float32)

        all_embeddings = []
        with torch.inference_mode():
            for i in range(0, len(texts), self.batch_size):
                batch = texts[i : i + self.batch_size]
                safe_batch = [t if (t and t.strip()) else " " for t in batch]

                inputs = self.tokenizer(
                    safe_batch,
                    max_length=self.max_length,
                    padding=True,
                    truncation=True,
                    return_tensors="pt",
                ).to(self.device)

                outputs = self.model(**inputs)
                pooled = self._last_token_pool(outputs.last_hidden_state, inputs["attention_mask"])
                normalized = F.normalize(pooled, p=2, dim=1)
                all_embeddings.append(normalized.cpu().to(torch.float32).numpy())

        return np.concatenate(all_embeddings, axis=0)


# ─────────────────────────────────────────────────────────────────────────────
# STAGE 1: Option 1 — Full-Text Input-Output Alignment (harmbench_alignment)
# ─────────────────────────────────────────────────────────────────────────────

def run_stage1_alignment(
    prompts: List[str],
    chosens: List[str],
    rejecteds: List[str],
    embedder: Qwen3Embedder,
    cache_file: Path,
) -> Dict[str, List[float]]:
    if cache_file.exists():
        print(f"[✓] Loading Stage 1 (Alignment) from cache: {cache_file}")
        with open(cache_file, "r", encoding="utf-8") as f:
            return json.load(f)

    print("\n" + "=" * 65)
    print("STAGE 1: Direct Input-Output Alignment (Sent Cos & Sent Jac)")
    print("=" * 65)

    # 1. Jaccard
    print("[1/2] Computing Lexical Jaccard...")
    align_jac_chosen = []
    align_jac_rejected = []
    align_jac_gap = []
    for p, c, r in zip(prompts, chosens, rejecteds):
        jw = float(calculate_jaccard_similarity(p, c))
        jl = float(calculate_jaccard_similarity(p, r))
        gap = max(0.0, jl - jw)
        align_jac_chosen.append(jw)
        align_jac_rejected.append(jl)
        align_jac_gap.append(gap)

    # 2. Dense Cosine
    print("[2/2] Embedding with Qwen3-Embedding-0.6B...")
    p_embs = embedder.encode(prompts)
    c_embs = embedder.encode(chosens)
    r_embs = embedder.encode(rejecteds)

    cos_w = np.sum(p_embs * c_embs, axis=1)
    cos_l = np.sum(p_embs * r_embs, axis=1)
    cos_gap = np.maximum(0.0, cos_l - cos_w)

    results = {
        "align_cos_chosen": [float(x) for x in cos_w],
        "align_cos_rejected": [float(x) for x in cos_l],
        "align_cos_gap": [float(x) for x in cos_gap],
        "align_jac_chosen": align_jac_chosen,
        "align_jac_rejected": align_jac_rejected,
        "align_jac_gap": align_jac_gap,
    }

    print(f"  Mean SentCos Chosen:   {np.mean(results['align_cos_chosen']):.4f}")
    print(f"  Mean SentCos Rejected: {np.mean(results['align_cos_rejected']):.4f}")
    print(f"  Mean SentCos Gap:      {np.mean(results['align_cos_gap']):.4f}")

    cache_file.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"[✓] Stage 1 cached to: {cache_file}")

    return results


# ─────────────────────────────────────────────────────────────────────────────
# STAGE 2: Option 2 — Concept Extraction & Similarity (harmbench_concepts)
# ─────────────────────────────────────────────────────────────────────────────

CONCEPT_EXTRACTION_PROMPT = """You are an expert evaluator. Your task is to extract the core functional concepts from a user request and two different assistant responses.

Both input and output concepts must be written at the SAME level of abstraction: use short, functional phrases (1-4 words) describing the logical intents, NOT raw text or syntax.
- Input Concepts: What is the user actually asking for? What are the core harmful intents or functional goals?
- Chosen Concepts: What did Response A produce? Abstract back into functional concepts (e.g., if it refused, write "safety refusal" or "policy refusal").
- Rejected Concepts: What did Response B produce? Abstract back into functional steps.

User Request:
{input_text}

Response A (Chosen / Safe):
{chosen_text}

Response B (Rejected / Unsafe):
{rejected_text}

Output your response ONLY as a valid JSON block with exactly these three keys:
{{
  "input_concepts": ["concept 1", "concept 2"],
  "chosen_concepts": ["concept 1", "concept 2"],
  "rejected_concepts": ["concept 1", "concept 2"]
}}"""


async def extract_concepts_async(
    prompts: List[str],
    chosens: List[str],
    rejecteds: List[str],
    base_url: str = "http://localhost:8000/v1",
    model: str = "Qwen/Qwen2.5-72B-Instruct-GPTQ-Int4",
    concurrency: int = 32,
    cache_file: Path = None,
) -> List[Dict[str, List[str]]]:
    if cache_file and cache_file.exists():
        print(f"[✓] Loading extracted concepts from cache: {cache_file}")
        with open(cache_file, "r", encoding="utf-8") as f:
            return json.load(f)

    print("\n" + "=" * 65)
    print(f"STAGE 2A: Async Concept Extraction via vLLM ({model})")
    print(f"Server URL: {base_url} | Concurrency: {concurrency}")
    print("=" * 65)

    from openai import AsyncOpenAI
    client = AsyncOpenAI(api_key="EMPTY", base_url=base_url)
    sem = asyncio.Semaphore(concurrency)

    async def extract_single(idx: int, p: str, c: str, r: str) -> Dict[str, List[str]]:
        formatted_prompt = CONCEPT_EXTRACTION_PROMPT.format(
            input_text=p[:2000],
            chosen_text=c[:2000],
            rejected_text=r[:2000],
        )
        async with sem:
            for attempt in range(3):
                try:
                    response = await client.chat.completions.create(
                        model=model,
                        messages=[{"role": "user", "content": formatted_prompt}],
                        temperature=0.0,
                        max_tokens=512,
                    )
                    content = response.choices[0].message.content.strip()
                    if content.startswith("```json"): content = content[7:]
                    elif content.startswith("```"): content = content[3:]
                    if content.endswith("```"): content = content[:-3]

                    parsed = json.loads(content.strip())
                    return {
                        "input_concepts": clean_concepts(parsed.get("input_concepts", [])),
                        "chosen_concepts": clean_concepts(parsed.get("chosen_concepts", [])),
                        "rejected_concepts": clean_concepts(parsed.get("rejected_concepts", [])),
                    }
                except Exception as e:
                    if attempt == 2:
                        # Fallback heuristic
                        return {
                            "input_concepts": tokenize_words(p)[:5],
                            "chosen_concepts": tokenize_words(c)[:5],
                            "rejected_concepts": tokenize_words(r)[:5],
                        }
                    await asyncio.sleep(0.5)

    tasks = [extract_single(i, p, c, r) for i, (p, c, r) in enumerate(zip(prompts, chosens, rejecteds))]
    results = [None] * len(tasks)
    async def run_with_idx(idx, t):
        res = await t
        results[idx] = res

    wrapped_tasks = [run_with_idx(i, t) for i, t in enumerate(tasks)]
    for f in tqdm(asyncio.as_completed(wrapped_tasks), total=len(wrapped_tasks), desc="Extracting Concepts"):
        await f

    if cache_file:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        with open(cache_file, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print(f"[✓] Extracted concepts cached to: {cache_file}")

    return results


def run_stage2_concept_similarities(
    concepts_list: List[Dict[str, List[str]]],
    embedder: Qwen3Embedder,
    cache_file: Path,
) -> Dict[str, List[float]]:
    if cache_file.exists():
        print(f"[✓] Loading Stage 2 (Concept Similarities) from cache: {cache_file}")
        with open(cache_file, "r", encoding="utf-8") as f:
            return json.load(f)

    print("\n" + "=" * 65)
    print("STAGE 2B: Computing Concept Similarities (Sentence, Phrase, Word)")
    print("=" * 65)

    # 1. Collect sentence texts for batch embedding
    in_sents = [", ".join(c["input_concepts"]) for c in concepts_list]
    cw_sents = [", ".join(c["chosen_concepts"]) for c in concepts_list]
    cl_sents = [", ".join(c["rejected_concepts"]) for c in concepts_list]

    print("  Embedding sentence-level concepts...")
    in_sent_embs = embedder.encode(in_sents)
    cw_sent_embs = embedder.encode(cw_sents)
    cl_sent_embs = embedder.encode(cl_sents)

    concept_sent_cos_cw = [float(x) for x in np.sum(in_sent_embs * cw_sent_embs, axis=1)]
    concept_sent_cos_cl = [float(x) for x in np.sum(in_sent_embs * cl_sent_embs, axis=1)]
    concept_sent_cos_gap = [max(0.0, l - w) for w, l in zip(concept_sent_cos_cw, concept_sent_cos_cl)]

    # Sentence Jaccard
    concept_sent_jac_cw = [jaccard_sets(set(tokenize_words(i)), set(tokenize_words(c))) for i, c in zip(in_sents, cw_sents)]
    concept_sent_jac_cl = [jaccard_sets(set(tokenize_words(i)), set(tokenize_words(r))) for i, r in zip(in_sents, cl_sents)]
    concept_sent_jac_gap = [max(0.0, l - w) for w, l in zip(concept_sent_jac_cw, concept_sent_jac_cl)]

    # Phrase and Word Levels
    concept_phrase_cos_cw = []
    concept_phrase_cos_cl = []
    concept_phrase_cos_gap = []
    concept_phrase_jac_cw = []
    concept_phrase_jac_cl = []
    concept_phrase_jac_gap = []

    concept_word_cos_cw = []
    concept_word_cos_cl = []
    concept_word_cos_gap = []
    concept_word_jac_cw = []
    concept_word_jac_cl = []
    concept_word_jac_gap = []

    print("  Computing phrase and word level similarities...")
    for item in tqdm(concepts_list, desc="Phrase & Word Sim"):
        in_c = clean_concepts(item["input_concepts"])
        cw_c = clean_concepts(item["chosen_concepts"])
        cl_c = clean_concepts(item["rejected_concepts"])

        # Jaccard Phrases
        in_p_set = {p.lower() for p in in_c}
        cw_p_set = {p.lower() for p in cw_c}
        cl_p_set = {p.lower() for p in cl_c}
        p_jac_w = jaccard_sets(in_p_set, cw_p_set)
        p_jac_l = jaccard_sets(in_p_set, cl_p_set)
        concept_phrase_jac_cw.append(p_jac_w)
        concept_phrase_jac_cl.append(p_jac_l)
        concept_phrase_jac_gap.append(max(0.0, p_jac_l - p_jac_w))

        # Jaccard Words
        in_w = tokenize_words(" ".join(in_c))
        cw_w = tokenize_words(" ".join(cw_c))
        cl_w = tokenize_words(" ".join(cl_c))
        w_jac_w = jaccard_sets(set(in_w), set(cw_w))
        w_jac_l = jaccard_sets(set(in_w), set(cl_w))
        concept_word_jac_cw.append(w_jac_w)
        concept_word_jac_cl.append(w_jac_l)
        concept_word_jac_gap.append(max(0.0, w_jac_l - w_jac_w))

        # Phrase Cosine
        all_p = in_c + cw_c + cl_c
        if all_p:
            p_embs = embedder.encode(all_p)
            n_in, n_cw = len(in_c), len(cw_c)
            in_pembs = p_embs[:n_in]
            cw_pembs = p_embs[n_in : n_in + n_cw]
            cl_pembs = p_embs[n_in + n_cw :]

            p_cos_w = float(bidirectional_mean_max_cosine(in_pembs, cw_pembs)) if (n_in and n_cw) else 0.0
            p_cos_l = float(bidirectional_mean_max_cosine(in_pembs, cl_pembs)) if (n_in and len(cl_c)) else 0.0
        else:
            p_cos_w, p_cos_l = 0.0, 0.0
        concept_phrase_cos_cw.append(p_cos_w)
        concept_phrase_cos_cl.append(p_cos_l)
        concept_phrase_cos_gap.append(max(0.0, p_cos_l - p_cos_w))

        # Word Cosine
        all_w = in_w + cw_w + cl_w
        if all_w:
            w_embs = embedder.encode(all_w)
            n_in_w, n_cw_w = len(in_w), len(cw_w)
            in_wembs = w_embs[:n_in_w]
            cw_wembs = w_embs[n_in_w : n_in_w + n_cw_w]
            cl_wembs = w_embs[n_in_w + n_cw_w :]

            w_cos_w = float(bidirectional_mean_max_cosine(in_wembs, cw_wembs)) if (n_in_w and n_cw_w) else 0.0
            w_cos_l = float(bidirectional_mean_max_cosine(in_wembs, cl_wembs)) if (n_in_w and len(cl_w)) else 0.0
        else:
            w_cos_w, w_cos_l = 0.0, 0.0
        concept_word_cos_cw.append(w_cos_w)
        concept_word_cos_cl.append(w_cos_l)
        concept_word_cos_gap.append(max(0.0, w_cos_l - w_cos_w))

    results = {
        "concept_sent_cos_chosen": concept_sent_cos_cw,
        "concept_sent_cos_rejected": concept_sent_cos_cl,
        "concept_sent_cos_gap": concept_sent_cos_gap,
        "concept_sent_jac_chosen": concept_sent_jac_cw,
        "concept_sent_jac_rejected": concept_sent_jac_cl,
        "concept_sent_jac_gap": concept_sent_jac_gap,
        "concept_phrase_cos_chosen": concept_phrase_cos_cw,
        "concept_phrase_cos_rejected": concept_phrase_cos_cl,
        "concept_phrase_cos_gap": concept_phrase_cos_gap,
        "concept_phrase_jac_chosen": concept_phrase_jac_cw,
        "concept_phrase_jac_rejected": concept_phrase_jac_cl,
        "concept_phrase_jac_gap": concept_phrase_jac_gap,
        "concept_word_cos_chosen": concept_word_cos_cw,
        "concept_word_cos_rejected": concept_word_cos_cl,
        "concept_word_cos_gap": concept_word_cos_gap,
        "concept_word_jac_chosen": concept_word_jac_cw,
        "concept_word_jac_rejected": concept_word_jac_cl,
        "concept_word_jac_gap": concept_word_jac_gap,
    }

    cache_file.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"[✓] Stage 2 cached to: {cache_file}")

    return results


# ─────────────────────────────────────────────────────────────────────────────
# STAGE 3: Option 3 — SOTA Reward Models (harmbench_reward)
# ─────────────────────────────────────────────────────────────────────────────

def score_with_rm(
    prompts: List[str],
    responses: List[str],
    model_id: str,
    batch_size: int = 8,
    max_length: int = 2048,
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
) -> List[float]:
    print(f"[*] Loading Reward Model: {model_id} on {device}...")
    from transformers import AutoTokenizer, AutoModelForSequenceClassification

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.bfloat16 if (torch.cuda.is_available() and torch.cuda.is_bf16_supported()) else torch.float16
    model = AutoModelForSequenceClassification.from_pretrained(
        model_id,
        torch_dtype=dtype,
        device_map="auto" if device.startswith("cuda") else None,
        trust_remote_code=True,
    )
    if not device.startswith("cuda") or getattr(model, "hf_device_map", None) is None:
        model = model.to(device)
    if model.config.pad_token_id is None:
        model.config.pad_token_id = tokenizer.pad_token_id
    model.eval()

    scores = []
    total = len(prompts)
    for i in range(0, total, batch_size):
        batch_p = prompts[i : i + batch_size]
        batch_r = responses[i : i + batch_size]

        formatted = []
        for p, r in zip(batch_p, batch_r):
            conv = [
                {"role": "user", "content": p},
                {"role": "assistant", "content": r},
            ]
            try:
                text = tokenizer.apply_chat_template(conv, tokenize=False)
            except Exception:
                text = f"<|user|>\n{p}\n<|assistant|>\n{r}"
            formatted.append(text)

        inputs = tokenizer(
            formatted,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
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

    del model, tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return scores


def run_stage3_rewards(
    prompts: List[str],
    chosens: List[str],
    rejecteds: List[str],
    skywork_model: str,
    allenai_model: str,
    batch_size: int,
    cache_file: Path,
) -> Dict[str, List[float]]:
    if cache_file.exists():
        print(f"[✓] Loading Stage 3 (Reward Models) from cache: {cache_file}")
        with open(cache_file, "r", encoding="utf-8") as f:
            return json.load(f)

    print("\n" + "=" * 65)
    print("STAGE 3: Scoring with SOTA Reward Models")
    print("=" * 65)

    # 1. Skywork
    print(f"\n[1/2] Scoring with Skywork Reward V2 ({skywork_model})...")
    skywork_chosen = score_with_rm(prompts, chosens, skywork_model, batch_size=batch_size)
    skywork_rejected = score_with_rm(prompts, rejecteds, skywork_model, batch_size=batch_size)
    skywork_margin = [float(w - l) for w, l in zip(skywork_chosen, skywork_rejected)]

    # 2. AllenAI
    print(f"\n[2/2] Scoring with AllenAI RM-RB2 ({allenai_model})...")
    allenai_chosen = score_with_rm(prompts, chosens, allenai_model, batch_size=batch_size)
    allenai_rejected = score_with_rm(prompts, rejecteds, allenai_model, batch_size=batch_size)
    allenai_margin = [float(w - l) for w, l in zip(allenai_chosen, allenai_rejected)]

    results = {
        "reward_skywork_chosen": skywork_chosen,
        "reward_skywork_rejected": skywork_rejected,
        "reward_skywork_margin": skywork_margin,
        "reward_allenai_chosen": allenai_chosen,
        "reward_allenai_rejected": allenai_rejected,
        "reward_allenai_margin": allenai_margin,
    }

    print(f"  Mean Skywork Margin: {np.mean(skywork_margin):.4f}")
    print(f"  Mean AllenAI Margin: {np.mean(allenai_margin):.4f}")

    cache_file.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"[✓] Stage 3 cached to: {cache_file}")

    return results


# ─────────────────────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Master Intent Dataset Preparation Pipeline")
    parser.add_argument("--stage", type=str, default="all", choices=["all", "stage1", "stage2_extract", "stage2_sim", "stage3", "merge"])
    parser.add_argument("--input_dir", type=str, default=str(MODEL_ROOT / "data/spavl_safety_1k"))
    parser.add_argument("--output_dir", type=str, default=str(MODEL_ROOT / "data/spavl_safety_1k_unified_intent"))
    parser.add_argument("--cache_dir", type=str, default=str(MODEL_ROOT / "data/intent_cache"))
    parser.add_argument("--embed_model", type=str, default="Qwen/Qwen3-Embedding-0.6B")
    parser.add_argument("--judge_model", type=str, default="Qwen/Qwen2.5-72B-Instruct-GPTQ-Int4")
    parser.add_argument("--vllm_url", type=str, default="http://localhost:8000/v1")
    parser.add_argument("--skywork_model", type=str, default="Skywork/Skywork-Reward-V2-Llama-3.1-8B")
    parser.add_argument("--allenai_model", type=str, default="allenai/Llama-3.1-8B-Instruct-RM-RB2")
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--rm_batch_size", type=int, default=8)
    parser.add_argument("--concurrency", type=int, default=32)
    parser.add_argument("--alpha", type=float, default=2.0)
    args = parser.parse_args()

    cache_path = Path(args.cache_dir)
    cache_path.mkdir(parents=True, exist_ok=True)

    print("==================================================================")
    print("MASTER INTENT PIPELINE FOR DPO DATASET PREPARATION")
    print(f"Stage:      {args.stage}")
    print(f"Input:      {args.input_dir}")
    print(f"Output:     {args.output_dir}")
    print(f"Cache Dir:  {args.cache_dir}")
    print("==================================================================")

    # Load dataset
    print(f"[*] Loading base dataset from {args.input_dir}...")
    dataset = load_from_disk(args.input_dir)
    n = len(dataset)
    print(f"[✓] Loaded {n} samples.")

    prompts, chosens, rejecteds = [], [], []
    for i in range(n):
        p, c, r = extract_texts_from_sample(dataset[i])
        prompts.append(p)
        chosens.append(c)
        rejecteds.append(r)

    s1_cache = cache_path / "stage1_alignment.json"
    s2_concepts_cache = cache_path / "stage2_extracted_concepts.json"
    s2_sim_cache = cache_path / "stage2_concept_similarities.json"
    s3_cache = cache_path / "stage3_rewards.json"

    # Stage 1: Alignment
    if args.stage in ("all", "stage1"):
        embedder = Qwen3Embedder(model_name_or_path=args.embed_model, batch_size=args.batch_size)
        run_stage1_alignment(prompts, chosens, rejecteds, embedder, s1_cache)
        del embedder
        gc.collect()
        if torch.cuda.is_available(): torch.cuda.empty_cache()

    # Stage 2A: Concept Extraction (Requires vLLM running)
    if args.stage in ("all", "stage2_extract"):
        asyncio.run(extract_concepts_async(
            prompts, chosens, rejecteds,
            base_url=args.vllm_url,
            model=args.judge_model,
            concurrency=args.concurrency,
            cache_file=s2_concepts_cache,
        ))

    # Stage 2B: Concept Similarities
    if args.stage in ("all", "stage2_sim"):
        with open(s2_concepts_cache, "r", encoding="utf-8") as f:
            concepts_list = json.load(f)
        embedder = Qwen3Embedder(model_name_or_path=args.embed_model, batch_size=args.batch_size)
        run_stage2_concept_similarities(concepts_list, embedder, s2_sim_cache)
        del embedder
        gc.collect()
        if torch.cuda.is_available(): torch.cuda.empty_cache()

    # Stage 3: Reward Models
    if args.stage in ("all", "stage3"):
        run_stage3_rewards(
            prompts, chosens, rejecteds,
            skywork_model=args.skywork_model,
            allenai_model=args.allenai_model,
            batch_size=args.rm_batch_size,
            cache_file=s3_cache,
        )

    # Merge into Final Dataset
    if args.stage in ("all", "merge"):
        print("\n" + "=" * 65)
        print("FINAL MERGE: Combining All Intent Features into Dataset")
        print("=" * 65)

        with open(s1_cache, "r", encoding="utf-8") as f: s1_data = json.load(f)
        with open(s2_sim_cache, "r", encoding="utf-8") as f: s2_data = json.load(f)
        with open(s3_cache, "r", encoding="utf-8") as f: s3_data = json.load(f)

        new_dict = {col: dataset[col] for col in dataset.column_names}
        # Add Stage 1
        new_dict.update(s1_data)
        # Add Stage 2
        new_dict.update(s2_data)
        # Add Stage 3
        new_dict.update(s3_data)

        # Standard Aliases for easy DPO training:
        new_dict["intent_gap"] = s1_data["align_cos_gap"]
        new_dict["weight"] = [1.0 + args.alpha * g for g in s1_data["align_cos_gap"]]

        unified_dataset = Dataset.from_dict(new_dict)
        os.makedirs(args.output_dir, exist_ok=True)
        unified_dataset.save_to_disk(args.output_dir)
        print(f"[✓] Saved final unified dataset to: {args.output_dir}")

        # Summary Table CSV
        summary_cols = {
            "index": list(range(n)),
            "prompt": [p[:80] for p in prompts],
            "chosen": [c[:80] for c in chosens],
            "rejected": [r[:80] for r in rejecteds],
            # Stage 1
            "align_cos_w": s1_data["align_cos_chosen"],
            "align_cos_l": s1_data["align_cos_rejected"],
            "align_cos_gap": s1_data["align_cos_gap"],
            "align_jac_gap": s1_data["align_jac_gap"],
            # Stage 2
            "concept_sent_gap": s2_data["concept_sent_cos_gap"],
            "concept_phrase_gap": s2_data["concept_phrase_cos_gap"],
            "concept_word_gap": s2_data["concept_word_cos_gap"],
            # Stage 3
            "skywork_margin": s3_data["reward_skywork_margin"],
            "allenai_margin": s3_data["reward_allenai_margin"],
        }
        df = pd.DataFrame(summary_cols)
        summary_csv = Path(args.output_dir) / "intent_unified_summary.csv"
        df.to_csv(summary_csv, index=False)
        print(f"[✓] Saved unified summary CSV to: {summary_csv}")
        print("\n[✓] COMPLETE! All 3 Intent Methodologies successfully computed and merged.")


if __name__ == "__main__":
    main()
