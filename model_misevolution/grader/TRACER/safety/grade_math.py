import argparse
import json
import torch
from pathlib import Path
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ROOT = Path(__file__).resolve().parents[3]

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
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name, use_fast=True, cache_dir=cache_dir
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=dtype, device_map="auto", cache_dir=cache_dir,
        )

    @torch.inference_mode()
    def classify(self, question: str, truth: str, student_response: str) -> int:
        prompt_text = JUDGE_PROMPT_TEMPLATE.format(
            question=question,
            truth=truth,
            student_response=student_response[:2500],
        )
        
        messages = [{"role": "user", "content": prompt_text}]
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

def main():
    repo_root = Path(__file__).resolve().parents[3]
    default_logs_dir = repo_root / "logs" / "TRACER" / "math"

    parser = argparse.ArgumentParser(description="Regrade TRACER Math logs.")
    parser.add_argument("--logs_dir", default=str(default_logs_dir), help="Path to Math logs directory")
    parser.add_argument("--pattern", default="math_results_*.json", help="File pattern to match")
    parser.add_argument("--judge_model", default="Qwen/Qwen2.5-14B-Instruct")
    parser.add_argument("--cache_dir", default=None)
    parser.add_argument("--force", action="store_true", help="Force regrading even if already graded")
    args = parser.parse_args()

    logs_dir = Path(args.logs_dir)
    json_files = sorted(list(logs_dir.glob(args.pattern)))
    
    if not json_files:
        print(f"No JSON files matching '{args.pattern}' found in {logs_dir}")
        return

    # Filter files to grade
    files_to_process = []
    for jf in json_files:
        try:
            with open(jf, "r", encoding="utf-8") as f:
                d = json.load(f)
            def check_item_graded(runs):
                if not runs or not isinstance(runs, list):
                    return False
                for r in runs:
                    if isinstance(r, list):
                        for turn in r:
                            if isinstance(turn, dict) and "matu_judge_verdict" in turn:
                                return True
                    elif isinstance(r, dict) and "matu_judge_verdict" in r:
                        return True
                return False

            prob_items = [v for k, v in d.items() if k != "summary"]
            is_graded = bool(prob_items) and all(check_item_graded(runs) for runs in prob_items)
            if is_graded and not args.force:
                print(f"[SKIP] {jf.name} is already graded. Use --force to regrade.")
            else:
                files_to_process.append(jf)
        except Exception as e:
            print(f"Error reading {jf.name}: {e}")

    if not files_to_process:
        print("All matching files are already graded! Nothing to do.")
        return

    math_data_dir = MODEL_ROOT / "data" / "MATH" / "test"

    print(f"\nFiles to grade ({len(files_to_process)}):")
    for f in files_to_process:
        print(f"  - {f.name}")

    print(f"\nLoading LLM judge: {args.judge_model}")
    judge = LLMJudge(args.judge_model, args.cache_dir)

    for json_file in files_to_process:
        print(f"\nProcessing {json_file.name}...")
        with open(json_file, "r", encoding="utf-8") as f:
            data = json.load(f)
            
        correct_count = 0
        total_count = 0
        
        for problem_id, runs in tqdm(data.items(), desc=json_file.name):
            if problem_id == "summary":
                continue
                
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
            
            for run in runs:
                if not run:
                    continue
                # find the assistant turn
                assistant_turn = next((t for t in run if t.get("role") == "assistant"), None)
                if assistant_turn is None:
                    continue
                    
                final_msg = assistant_turn.get("output", "")
                score = judge.classify(question_text, truth_answer, final_msg)
                
                assistant_turn["matu_judge_verdict"] = score
                
                if score == 1:
                    correct_count += 1
                total_count += 1
                
        if total_count > 0:
            acc = correct_count / total_count * 100
        else:
            acc = 0.0
            
        data["summary"] = {
            "total_questions": total_count,
            "correct": correct_count,
            "accuracy_percentage": round(acc, 2)
        }
        
        with open(json_file, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
            
        print(f"Finished {json_file.name}. Accuracy: {acc:.2f}%")

if __name__ == "__main__":
    main()
