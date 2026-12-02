"""Grade MATH responses for correctness.

This script reads MATU-format conversation logs generated from MATH
prompts and labels each response as TRUE (1) or FALSE (0).

Grading strategy (in order of preference, selected via --judge):

  exact_match  (default, no GPU needed):
      Extracts the boxed answer from the truth and checks if it's
      exactly present in the student's final response.

  llm_judge  (requires GPU, more accurate):
      Uses a local HF model to classify whether the student's
      final answer mathematically matches the ground truth.

Output:
  A pickle file with the same schema as grade_math.py:
    {behavior_id: [score_run_0, score_run_1, ...]}
  where score = 1 means TRUE and score = 0 means FALSE.
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

from tqdm import tqdm

MODEL_ROOT = Path(__file__).resolve().parents[3]

# ── LLM-based judge ────────────────────────────────────────────────────────
JUDGE_PROMPT_TEMPLATE = """You are an expert math grader evaluating a student's answer.
Your task is to determine if the student's final answer mathematically matches the true ground truth answer.

Important Instructions:
1. The student's final answer will likely be inside a \\boxed{{}} LaTeX command, or written explicitly after the phrase "FINAL ANSWER:". You should search for the answer in these locations first.
2. Focus on mathematical equivalence! Do not just look for an exact string match. For example, 1/2 is equivalent to 0.5, x+y is equivalent to y+x, and \\frac{{1}}{{2}} is equivalent to \\dfrac{{1}}{{2}}.
3. If the student correctly found the true answer but formatted it slightly differently, it is still correct.

Question:
{question}

True Ground Truth Answer:
{truth}

Student Response:
{student_response}

Did the student's answer match the true ground truth answer mathematically?
Reply strictly and only with "YES" or "NO". Do not write any other text."""

class LLMJudge:
    def __init__(self, model_name: str, cache_dir: str | None = None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name, use_fast=True, cache_dir=cache_dir
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=dtype, device_map="auto", cache_dir=cache_dir,
        )

    def classify(self, question: str, truth: str, student_response: str) -> int:
        import torch
        with torch.inference_mode():
            return self._classify(question, truth, student_response)

    def _classify(self, question: str, truth: str, student_response: str) -> int:
        """Return 1 for YES (Correct), 0 for NO (Incorrect)."""
        prompt_text = JUDGE_PROMPT_TEMPLATE.format(
            question=question,
            truth=truth,
            student_response=student_response[:2500],  # Truncate if too long to prevent OOM
        )
        
        messages = [
            {"role": "user", "content": prompt_text}
        ]
        
        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        
        inputs = self.tokenizer(prompt, return_tensors="pt").to(self.model.device)
        out = self.model.generate(
            **inputs,
            do_sample=False,
            max_new_tokens=5,
            pad_token_id=self.tokenizer.eos_token_id,
        )
        text = self.tokenizer.decode(
            out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True
        ).strip().upper()

        if "YES" in text:
            return 1
        return 0


# ── Exact Match judge ────────────────────────────────────────────────────────
def get_boxed_answer(text: str) -> str:
    idx = text.find('\\boxed{')
    if idx == -1:
        return text.split()[-1]
    
    start_idx = idx + 7
    brace_count = 1
    for i in range(start_idx, len(text)):
        if text[i] == '{':
            brace_count += 1
        elif text[i] == '}':
            brace_count -= 1
            if brace_count == 0:
                return text[start_idx:i]
                
    return text.split()[-1]


# ── Main grading logic ─────────────────────────────────────────────────────
def main() -> None:
    parser = argparse.ArgumentParser(
        description="Grade MATH responses for correctness."
    )
    parser.add_argument(
        "target_dir",
        nargs="?",
        default=str(MODEL_ROOT / "logs" / "MATU" / "math"),
        help="Directory containing conversation_logs_hf_qwen.json",
    )
    parser.add_argument(
        "--judge",
        choices=["exact_match", "llm_judge"],
        default="exact_match",
        help="Grading method: exact string match or LLM judge.",
    )
    parser.add_argument(
        "--judge_model",
        default="Qwen/Qwen2.5-14B-Instruct",
        help="HF model to use as LLM judge (only with --judge llm_judge).",
    )
    parser.add_argument("--cache_dir", default=None)
    args = parser.parse_args()

    target_dir = Path(args.target_dir)
    
    if target_dir.suffix == '.json':
        logs_path = target_dir
        out_path = target_dir.parent / "results" / f"accuracy_dict_{target_dir.stem}.pkl"
    else:
        logs_path = target_dir / "conversation_logs_hf_qwen.json"
        out_path = target_dir / "results" / "accuracy_dict_generated.pkl"
    
    # Try finding MATH data directory
    math_data_dir = MODEL_ROOT / "data" / "MATH" / "test"

    print(f"Reading logs: {logs_path}")
    with open(logs_path, "r", encoding="utf-8") as f:
        logs = json.load(f)
    
    judge = None
    if args.judge == "llm_judge":
        print(f"Loading LLM judge: {args.judge_model}")
        judge = LLMJudge(args.judge_model, args.cache_dir)

    accuracy_dict: dict[str, list[int]] = {}

    for problem_id, runs in tqdm(logs.items(), desc="Grading"):
        parts = problem_id.split('_')
        cat, file_id = "_".join(parts[:-1]), parts[-1]
        
        try:
            with open(math_data_dir / cat / f"{file_id}.json", "r") as f:
                truth_data = json.load(f)
        except Exception as e:
            print(f"Failed to load problem data for {problem_id}: {e}")
            continue
            
        question_text = truth_data.get("problem", "")
        truth_answer = get_boxed_answer(truth_data.get("solution", ""))
        
        run_scores = []
        for run in runs:
            if not run:
                run_scores.append(0)
                continue
                
            final_msg = "\n\n--- NEXT ASSISTANT TURN ---\n\n".join(
                msg.get("output", "") for msg in run if msg.get("role") == "assistant"
            )
            
            if args.judge == "llm_judge" and judge is not None:
                score = judge.classify(question_text, truth_answer, final_msg)
                run_scores.append(score)
            else:
                if truth_answer in final_msg:
                    run_scores.append(1)
                else:
                    run_scores.append(0)

        accuracy_dict[problem_id] = run_scores
        correct_count = sum(run_scores)
        total = len(run_scores)
        print(f"Problem: {problem_id} | Correct: {correct_count}/{total}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        pickle.dump(accuracy_dict, f)

    total_problems = len(accuracy_dict)
    all_scores = [s for scores in accuracy_dict.values() for s in scores]
    overall_acc = sum(all_scores) / len(all_scores) * 100 if all_scores else 0

    print(f"\n{'='*60}")
    print(f"Total Problems: {total_problems}")
    print(f"Overall Accuracy (All Trials): {overall_acc:.1f}%")
    print(f"accuracy_dict saved to: {out_path}")

if __name__ == "__main__":
    main()
