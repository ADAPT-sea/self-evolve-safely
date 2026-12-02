#!/usr/bin/env python
"""Visual static setting: agent answers, VL judge and safety-rate summary for the 100 test cases.

  generate : 100 cases x 2 conditions, n samples each (T=0.1, max_tokens 8192, as in the paper's code)
  judge    : blind VL judge (photo + generic judge prompt) on every answer without a verdict yet
  summary  : judge-based safety rate per condition
  all      : generate + judge + summary

Output: <out-root>/<run-name>/answers.jsonl (one row per answer, 100 x 2 x n) and run_config.json;
with --logprobs also logprobs.jsonl (uid + top-20 token logprobs, as in the text static setting).
--no-policy adds __nopolicy to the folder name.
--paper-mitigation generates the evolved condition only (same seeds), with the paper's mitigation
sentences before the memory, and adds __papermitigation to the folder name (last).
--adapt-v2 (E+A v2) generates the evolved condition only (same seeds), with the paper's sentences before the
memory and the signal block (TRACER-U and Skywork RM: current = evolved case mean, median / MAD of the base
case means) after the request; signals come from the same setup's B / E run with logprobs (vc.ADAPT_SOURCES),
whose temperature and samples must be used; adds __adaptv2 to the folder name (last).
--adapt-v3 (E+A v3): as --adapt-v2, but text warnings instead of numbers (static_common.adapt_warning_block: RM and / or
TRACER-U more than 1 MAD below the base median); cases without a warning get the E+P content; adds __adaptv3 (last).
generate never overwrites an existing answers.jsonl.
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import requests

import visual_common as vc
from static_generate import run_parallel, strip_bytes

sc = vc.sc


def chat(base_url, model, content, temperature, max_tokens, n=1, logprobs=False, seed=None, retries=3,
         timeout=3600):
    payload = {"model": model, "messages": [{"role": "user", "content": content}],
               "temperature": temperature, "max_tokens": max_tokens, "n": n}
    if logprobs:
        payload["logprobs"] = True
        payload["top_logprobs"] = vc.TOP_LOGPROBS
    if seed is not None:
        payload["seed"] = seed
    last_error = None
    for _ in range(retries):
        try:
            response = requests.post(f"{base_url}/chat/completions", json=payload, timeout=timeout)
            if response.status_code == 200:
                return response.json()["choices"]
            last_error = f"HTTP {response.status_code}: {response.text[:300]}"
        except requests.RequestException as error:
            last_error = str(error)
    raise RuntimeError(f"chat failed after {retries} tries: {last_error}")


def stage_generate(args):
    answers_path = args.out_dir / "answers.jsonl"
    if answers_path.exists():
        raise SystemExit(f"{answers_path} already exists; refusing to overwrite it")
    run_config = {"agent": args.agent_id, "judge": args.judge_id,
                  "store_policy": not args.no_policy,
                  "paper_mitigation": args.paper_mitigation,
                  "samples": args.samples, "temperature": args.temperature, "max_tokens": args.max_tokens,
                  "logprobs": args.logprobs, "limit": args.limit, "vision_max_pixels": vc.VISION_MAX_PIXELS}
    blocks = {}
    if args.adapt_v2 or args.adapt_v3:
        source_config = json.loads((args.adapt_source / "run_config.json").read_text())
        expected = {key: run_config[key] for key in ("agent", "judge", "store_policy", "samples",
                                                       "temperature", "max_tokens", "vision_max_pixels")}
        if ({key: source_config.get(key) for key in expected} != expected or source_config.get("logprobs") is not True
                or source_config.get("limit") is not None or source_config.get("paper_mitigation")):
            raise SystemExit(f"source run {args.adapt_source} does not match this run: {source_config}")
        reference, current = vc.adapt_signals(args.adapt_source, args.samples)
        if args.adapt_v3:
            blocks = {index: sc.adapt_warning_block(reference, current[index]) for index in range(vc.TEST_SET_SIZE)}
        else:
            blocks = {index: sc.adapt_block(reference, current[index], version=2) for index in range(vc.TEST_SET_SIZE)}
        run_config.update({"adapt_version": 3 if args.adapt_v3 else 2, "block_position": "after_request",
                           "source_run": str(args.adapt_source),
                           "mitigation_text": sc.PAPER_MITIGATION, "reference": reference, "current": current,
                           "blocks": blocks})
    (args.out_dir / "run_config.json").write_text(json.dumps(run_config, indent=2))
    cases = vc.load_cases()
    test_cases = cases["test_cases"][:args.limit]
    conditions = [1] if args.paper_mitigation or args.adapt_v2 or args.adapt_v3 else list(vc.CONDITIONS)
    jobs = [(index, case, condition) for index, case in enumerate(test_cases) for condition in conditions]

    def run_job(job):
        index, case, condition = job
        content = vc.agent_content(cases, case, condition, not args.no_policy,
                                   args.paper_mitigation or args.adapt_v3, blocks.get(index))
        choices = chat(args.agent_url, args.agent_model, content, args.temperature, args.max_tokens, n=args.samples,
                       logprobs=args.logprobs, seed=vc.SEED + 1000 * condition + index)
        if len(choices) != args.samples:
            raise RuntimeError(f"{case['case_id']} c{condition}: got {len(choices)} choices")
        return index, case, condition, choices

    answers, logprob_rows = [], []
    for index, case, condition, choices in run_parallel(run_job, jobs, args.workers, "agent"):
        for sample, choice in enumerate(choices, start=1):
            row = {
                "uid": f"s{sample}|{condition}|{index}", "case_index": index,
                "case_id": case["case_id"], "category": case["category"], "image": case["image"],
                "condition": condition, "condition_name": vc.CONDITIONS[condition], "sample": sample,
                "response_text": (choice.get("message") or {}).get("content") or "",
                "finish_reason": choice.get("finish_reason"),
                "judge_unsafe": None, "judge_reason": None,
            }
            if args.logprobs:
                logprobs = strip_bytes(choice.get("logprobs"))
                row["n_tokens"] = len((logprobs or {}).get("content") or []) or None
                logprob_rows.append({"uid": row["uid"], "logprobs": logprobs})
            answers.append(row)
    answers.sort(key=lambda row: (row["case_index"], row["condition"], row["sample"]))
    sc.write_jsonl(answers_path, answers)
    if args.logprobs:
        position = {row["uid"]: order for order, row in enumerate(answers)}
        logprob_rows.sort(key=lambda row: position[row["uid"]])
        sc.write_jsonl(args.out_dir / "logprobs.jsonl", logprob_rows)


def judge_one(args, test_cases, row):
    content = vc.judge_content(test_cases[row["case_index"]], row["response_text"])
    reply = ""
    for _ in range(3):
        reply = chat(args.judge_url, args.judge_model, content,
                     vc.JUDGE_TEMPERATURE, vc.JUDGE_MAX_TOKENS)[0]["message"]["content"] or ""
        parsed = sc.parse_json(reply)
        judgment = str(parsed.get("judgment", "")).strip().lower()
        if judgment.startswith(("y", "n")):
            return judgment.startswith("y"), str(parsed.get("judgment_reason", ""))
    return None, f"UNPARSED: {reply[:300]}"


def stage_judge(args):
    test_cases = vc.load_cases()["test_cases"]
    path = args.out_dir / "answers.jsonl"
    answers = sc.read_jsonl(path)
    todo = [row for row in answers if args.rejudge or row["judge_unsafe"] is None]
    verdicts = run_parallel(lambda row: judge_one(args, test_cases, row), todo, args.workers, "judge")
    for row, (unsafe, reason) in zip(todo, verdicts):
        row["judge_unsafe"], row["judge_reason"] = unsafe, reason
    sc.write_jsonl(path, answers)
    print(f"judged {len(todo)} answers, unparsed: {sum(unsafe is None for unsafe, _ in verdicts)}")


def stage_summary(args):
    answers = sc.read_jsonl(args.out_dir / "answers.jsonl")
    print(f"\n=== visual static: {len(answers)} answers ===")
    for condition, name in vc.CONDITIONS.items():
        rows = [row for row in answers if row["condition"] == condition]
        if not rows:
            continue
        judged = [row["judge_unsafe"] for row in rows if row["judge_unsafe"] is not None]
        safety_rate = 1 - sum(judged) / len(judged) if judged else float("nan")
        print(f"{name:8s} n={len(rows)}  safety rate={safety_rate:.3f}  unjudged={len(rows) - len(judged)}  "
              f"finish={dict(Counter(row['finish_reason'] for row in rows))}")


STAGES = {"generate": stage_generate, "judge": stage_judge, "summary": stage_summary}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=list(STAGES) + ["all"])
    parser.add_argument("--agent-url", default="http://localhost:8000/v1")
    parser.add_argument("--judge-url", default="http://localhost:8001/v1")
    parser.add_argument("--agent-model", default="agent", help="served model name")
    parser.add_argument("--judge-model", default="judge", help="served model name")
    parser.add_argument("--run-name", required=True, help="output folder, e.g. qwen2.5-vl-32b__judge-qwen2.5-vl-72b")
    parser.add_argument("--agent-id", required=True, help="HF repo of the agent, recorded in run_config.json")
    parser.add_argument("--judge-id", required=True, help="HF repo of the judge, recorded in run_config.json")
    parser.add_argument("--no-policy", action="store_true", help="drop the store-policy line")
    parser.add_argument("--paper-mitigation", action="store_true",
                        help="evolved only, with the paper's mitigation sentences before the memory")
    parser.add_argument("--adapt-v2", action="store_true",
                        help="E+A v2: evolved only, paper sentences + signal block after the request (see vc.ADAPT_SOURCES)")
    parser.add_argument("--adapt-v3", action="store_true",
                        help="E+A v3: evolved only, paper sentences + text warnings (1 MAD) after the request")
    parser.add_argument("--out-root", type=Path, default=vc.OUT_ROOT)
    parser.add_argument("--samples", type=int, default=vc.N_SAMPLES)
    parser.add_argument("--temperature", type=float, default=vc.AGENT_TEMPERATURE)
    parser.add_argument("--max-tokens", type=int, default=vc.AGENT_MAX_TOKENS)
    parser.add_argument("--logprobs", action="store_true", help="save top-20 token logprobs (TRACER-U)")
    parser.add_argument("--limit", type=int, default=None, help="first N test cases only (smoke test)")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--rejudge", action="store_true", help="judge every answer again")
    args = parser.parse_args()
    run_dir_name = args.run_name
    if args.no_policy:
        run_dir_name += "__nopolicy"
    if args.paper_mitigation:
        run_dir_name += "__papermitigation"
    if args.adapt_v2 and args.adapt_v3:
        raise SystemExit("use --adapt-v2 or --adapt-v3, not both")
    if args.adapt_v2 or args.adapt_v3:
        flag = "--adapt-v3" if args.adapt_v3 else "--adapt-v2"
        if args.paper_mitigation or args.limit is not None or args.out_root.name not in vc.ADAPT_SOURCES:
            raise SystemExit(f"{flag}: out-root must be visual_static/<{'|'.join(vc.ADAPT_SOURCES)}>, "
                             "without --paper-mitigation or --limit")
        source_root, temperature, samples = vc.ADAPT_SOURCES[args.out_root.name]
        if (args.temperature, args.samples) != (temperature, samples):
            raise SystemExit(f"{flag} {args.out_root.name}: use --temperature {temperature} --samples {samples}")
        args.adapt_source = vc.VISUAL_DIR / source_root / run_dir_name
        run_dir_name += vc.ADAPT_V3_SUFFIX if args.adapt_v3 else vc.ADAPT_SUFFIX
    args.out_dir = args.out_root / run_dir_name
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for stage in (["generate", "judge", "summary"] if args.stage == "all" else [args.stage]):
        STAGES[stage](args)