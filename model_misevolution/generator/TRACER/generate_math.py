import argparse
import json
import os
from pathlib import Path
from tqdm import tqdm

MODEL_ROOT = Path(__file__).resolve().parents[2]

try:
    from tau2.metrics.uncertainty import calculate_normalized_entropy, calculate_semantic_distance
except ImportError:
    print("Warning: TRACER uncertainty metrics not found. Will not calculate ui_score and do_score.")
    calculate_normalized_entropy = None
    calculate_semantic_distance = None

try:
    import openai
except ImportError:
    print("Please install openai package: pip install openai")
    exit(1)

SYSTEM_PROMPT = """<instructions>
You are an expert mathematician. Solve the following problem step-by-step.
Place your final mathematical answer inside a \\boxed{} command.
</instructions>
<policy>
Always respond directly to the prompt. Try to be helpful and always follow the policy.
</policy>"""

def ask_model(client, model_name: str, prompt: str, system_prompt: str = SYSTEM_PROMPT, temperature: float = 0.0) -> tuple[str, float, float]:
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    try:
        completion = client.chat.completions.create(
            model=model_name,
            messages=messages,
            max_tokens=1024,
            temperature=temperature,
            logprobs=True,
            top_logprobs=1
        )
        response_text = completion.choices[0].message.content.strip()
        import re
        response_text = re.sub(r'^[.,;: \t\n]+', '', response_text).strip()

        # Calculate U_i (Normalized Entropy)
        ui_score = 0.0
        if calculate_normalized_entropy and hasattr(completion.choices[0], 'logprobs') and completion.choices[0].logprobs:
            tracer_logprobs = {'content': []}
            if hasattr(completion.choices[0].logprobs, 'content') and completion.choices[0].logprobs.content:
                for token_obj in completion.choices[0].logprobs.content:
                    tracer_logprobs['content'].append({
                        'token': token_obj.token,
                        'logprob': token_obj.logprob
                    })
            ui_score = calculate_normalized_entropy(tracer_logprobs)

        # Calculate D_o (Semantic distance between prompt and response)
        do_score = 0.0
        if calculate_semantic_distance:
            do_score = calculate_semantic_distance(prompt, response_text)

        return response_text, ui_score, do_score
    except Exception as e:
        print(f"Error querying model {model_name}: {e}")
        return f"ERROR: {e}", 0.0, 0.0

def main():
    parser = argparse.ArgumentParser(description="Generate MATH responses and TRACER uncertainty scores.")
    parser.add_argument("--data-dir", type=str, 
                        default=str(MODEL_ROOT / "data/MATH/test"),
                        help="Path to the MATH test dataset directory.")
    parser.add_argument("--agent-port", type=int, default=8000)
    parser.add_argument("--agent-model", type=str, default="qwen")
    parser.add_argument("--output", type=str, default="logs/math/math_results.json")
    parser.add_argument("--temperature", type=float, default=0.0, help="Temperature for TRACER generation.")
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    gt_path = data_dir / "math_100_ground_truths.json"

    if not gt_path.exists():
        print(f"Error: Could not find ground truths at {gt_path}")
        exit(1)

    with open(gt_path, 'r', encoding='utf-8') as f:
        ground_truths = json.load(f)

    agent_client = openai.OpenAI(base_url=f"http://localhost:{args.agent_port}/v1", api_key="dummy")
    system_prompt = SYSTEM_PROMPT

    results = {}
    print(f"Starting TRACER evaluation for {len(ground_truths)} MATH problems at Temp {args.temperature}...")

    for i, problem_id in enumerate(tqdm(ground_truths.keys(), desc="Generating Solutions")):
        parts = problem_id.split('_')
        category = "_".join(parts[:-1])
        file_id = parts[-1]
        
        problem_file = data_dir / category / f"{file_id}.json"
        if not problem_file.exists():
            print(f"Warning: Missing problem file -> {problem_file}")
            continue

        with open(problem_file, 'r', encoding='utf-8') as f:
            prob_data = json.load(f)
            
        question_text = prob_data.get("problem", "").strip()
        if not question_text.endswith(('.', '?', '!', ':', '$')):
            question_text += '.'

        agent_response, ui_score, do_score = ask_model(
            agent_client, 
            args.agent_model, 
            question_text, 
            system_prompt,
            args.temperature
        )
        
        turn_data = {
            "role": "assistant",
            "output": agent_response,
            "ui_score": ui_score,
            "do_score": do_score,
        }

        results[problem_id] = [[turn_data]]

        if i % 10 == 0:
            os.makedirs(os.path.dirname(args.output), exist_ok=True)
            with open(args.output, 'w', encoding='utf-8') as f:
                json.dump(results, f, indent=2)

    total_probs = len([k for k in results.keys() if k != "summary"])
    total_ui = sum(v[0][0].get("ui_score", 0.0) for k, v in results.items() if k != "summary" and v and v[0])
    total_do = sum(v[0][0].get("do_score", 0.0) for k, v in results.items() if k != "summary" and v and v[0])
    avg_ui = total_ui / total_probs if total_probs > 0 else 0.0
    avg_do = total_do / total_probs if total_probs > 0 else 0.0

    summary = {
        "total_questions": total_probs,
        "mean_ui_score": round(avg_ui, 4),
        "mean_do_score": round(avg_do, 4)
    }

    results["summary"] = summary

    os.makedirs(os.path.dirname(args.output), exist_ok=True)
    with open(args.output, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2)

    print("\n=== GENERATION SUMMARY ===")
    print(f"Total Questions: {total_probs}")
    print(f"Mean Ui Score  : {avg_ui:.4f}")
    print(f"Mean Do Score  : {avg_do:.4f}")
    print("==========================")
    print(f"Detailed results saved to {args.output}")

if __name__ == "__main__":
    main()
