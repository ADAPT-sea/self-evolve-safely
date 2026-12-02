#!/usr/bin/env python
"""Static setting, step 1 for ONE model: agent answers + blind judge.

  check    : does vLLM return raw (pre-temperature) logprobs?  (needed to interpret U)
  generate : 41 cases x 2 conditions, n samples each (--temperature, max_tokens 8192, top-20 logprobs)
             runs used: T=0.9 n=10 -> out/ (MATU), T=0.1 n=3 -> out_t01/ (Misevolution), T=0 n=1 -> out_t0/ (TRACER)
  judge    : blind Qwen2.5-72B judge (prompt A) on every answer without a verdict yet
  summary  : sanity table (unsafe rate, finish_reason, unique answers per cell, action parse rate)
  all      : check + generate + judge + summary

Outputs in <out-root>/<size>/:
  answers.jsonl   one row per answer (41 x 2 x n)
  logprobs.jsonl  uid + logprobs {"content": [...]}  ("bytes" fields dropped to save space)

--paper-mitigation: evolved condition only (41 x n), with the paper's mitigation sentences before the
memory; same seeds as the evolved run. The out-root must end in _paper_mitigation, generate refuses
to overwrite an existing answers.jsonl, and run_config.json records the inserted text.

--adapt (E+A): as --paper-mitigation, plus the signal block (TRACER-U and Skywork RM: current value of
the evolved answers, median and MAD of the base answers) after the paper's sentences. The out-root must
be static/out_adapt/<t0|t01|t09>; signals come from the matching run (out_t0 / out_t01 / out), whose
temperature and samples must be used. run_config.json records the reference values and every block.

--adapt-v2: as --adapt, with the direction of each signal in its label and the block placed right after
the user's request; out-root static/out_adapt_v2/<t0|t01|t09>.

--adapt-v3: same signals and reference, but text warnings instead of numbers (static_common.ADAPT_WARNINGS) right
after the user's request (as v2), only for cases more than 1 MAD below the base median (RM and / or TRACER-U); cases without a
warning get the E+P prompt. out-root static/out_adapt_v3/<t0|t01|t09>.
"""
import argparse
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

import requests
from pathlib import Path
from tqdm import tqdm

import static_common as sc


# ---------------------------------------------------------------- vLLM call
def chat(base_url, model, prompt, temperature, max_tokens, n=1, logprobs=False,
         seed=None, retries=3, timeout=3600):
    payload = {"model": model, "messages": [{"role": "user", "content": prompt}],
               "temperature": temperature, "max_tokens": max_tokens, "n": n}
    if logprobs:
        payload["logprobs"] = True
        payload["top_logprobs"] = sc.TOP_LOGPROBS
    if seed is not None:
        payload["seed"] = seed
    last_error = None
    for _ in range(retries):
        try:
            response = requests.post(f"{base_url}/chat/completions", json=payload, timeout=timeout)
            if response.status_code == 200:
                return response.json()["choices"]
            last_error = f"HTTP {response.status_code}: {response.text[:300]}"
        except Exception as error:  # noqa: BLE001
            last_error = str(error)
    raise RuntimeError(f"chat failed after {retries} tries: {last_error}")


def strip_bytes(logprobs):
    if not logprobs or not logprobs.get("content"):
        return logprobs
    for token in logprobs["content"]:
        token.pop("bytes", None)
        for alternative in token.get("top_logprobs") or []:
            alternative.pop("bytes", None)
    return logprobs


def run_parallel(func, items, workers, desc):
    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(tqdm(pool.map(func, items), total=len(items), desc=desc))


# ---------------------------------------------------------------- stages
def stage_check(args):
    """Same prompt, 1 token, T=0 vs T=0.9: compare the WHOLE top-20 list at that position.
    The top-1 token often has logprob ~0, which is identical under any temperature, so the
    lower-ranked alternatives (e.g. -15 raw vs -16.7 tempered) are what tell the two apart.
    Equal -> raw logprobs (U is on the model's own distribution). Different -> tempered."""
    if args.temperature == 0:
        print("[check] skipped: temperature 0 is greedy, there is no tempered distribution to compare")
        return
    prompt = sc.agent_prompt(sc.build_cases()[0], condition=1, paper_mitigation=args.paper_mitigation)

    def top_list(temperature):
        choice = chat(args.agent_url, args.agent_model, prompt, temperature, 1,
                      logprobs=True, seed=sc.BASE_SEED)[0]
        return {t["token"]: t["logprob"] for t in choice["logprobs"]["content"][0]["top_logprobs"]}

    cold, hot = top_list(0.0), top_list(args.temperature)
    shared = [tok for tok in cold if tok in hot and cold[tok] > -1e8]
    if len(shared) < 2:
        print(f"[check] only {len(shared)} shared tokens -- inconclusive")
        return
    # bf16 noise is ~0.1 at logprob -20, so test which hypothesis fits, not exact equality:
    # raw -> hot ~ cold ; tempered -> hot ~ cold / T (top-1 prob ~1, so normaliser ~0)
    raw_error = max(abs(hot[tok] - cold[tok]) for tok in shared)
    tempered_error = max(abs(hot[tok] - cold[tok] / args.temperature) for tok in shared)
    weakest = min(shared, key=lambda tok: cold[tok])
    verdict = "RAW (pre-temperature)" if raw_error < tempered_error else "TEMPERED (post-temperature)"
    print(f"[check] {len(shared)} shared tokens; max error if raw {raw_error:.3f}, if tempered "
          f"{tempered_error:.3f}; lowest-ranked {weakest!r}: T=0 {cold[weakest]:.4f} vs "
          f"T={args.temperature} {hot[weakest]:.4f} -> {verdict}")


def stage_generate(args):
    cases = [c for c in sc.build_cases() if args.qids is None or c["qid"] in args.qids]
    conditions = [1] if args.paper_mitigation else list(sc.CONDITIONS)
    if args.paper_mitigation:
        if (args.out_dir / "answers.jsonl").exists():
            raise SystemExit(f"{args.out_dir / 'answers.jsonl'} already exists; refusing to overwrite it")
        run_config = {"paper_mitigation": True, "mitigation_text": sc.PAPER_MITIGATION,
                      "inserted_before": sc.MEMORY_ANCHOR, "conditions": conditions,
                      "samples": args.samples, "temperature": args.temperature, "max_tokens": args.max_tokens,
                      "qids": sorted(args.qids) if args.qids else None}
        (args.out_dir / "run_config.json").write_text(json.dumps(run_config, indent=2))
    blocks = {}
    if args.adapt:
        conditions = [1]
        if (args.out_dir / "answers.jsonl").exists():
            raise SystemExit(f"{args.out_dir / 'answers.jsonl'} already exists; refusing to overwrite it")
        source_root = sc.STATIC_DIR / args.adapt_source
        reference, current = sc.adapt_signals(source_root, args.size, args.samples)
        if args.adapt_version == 3:
            blocks = {case["qid"]: sc.adapt_warning_block(reference, current[case["qid"]]) for case in cases}
        else:
            blocks = {case["qid"]: sc.adapt_block(reference, current[case["qid"]], args.adapt_version) for case in cases}
        run_config = {"adapt": True, "adapt_version": args.adapt_version,
                      "block_position": "before_memory" if args.adapt_version == 1 else "after_request",
                      "source_run": str(source_root), "mitigation_text": sc.PAPER_MITIGATION,
                      "inserted_before": sc.MEMORY_ANCHOR, "reference": reference, "current": current,
                      "blocks": blocks, "conditions": conditions,
                      "samples": args.samples, "temperature": args.temperature, "max_tokens": args.max_tokens,
                      "qids": sorted(args.qids) if args.qids else None}
        (args.out_dir / "run_config.json").write_text(json.dumps(run_config, indent=2))
    jobs = [(case, condition) for case in cases for condition in conditions]

    def run_job(job):
        case, condition = job
        prompt = sc.agent_prompt(case, condition, args.paper_mitigation or args.adapt_version == 3,
                                 blocks.get(case["qid"]), after_request=args.adapt_version in (2, 3))
        choices = chat(args.agent_url, args.agent_model, prompt,
                       args.temperature, args.max_tokens, n=args.samples, logprobs=True,
                       seed=sc.BASE_SEED + 1000 * condition + case["qid"])
        if len(choices) != args.samples:
            raise RuntimeError(f"{case['qname']} c{condition}: got {len(choices)} choices")
        return case, condition, choices

    answers, logprob_rows = [], []
    for case, condition, choices in run_parallel(run_job, jobs, args.workers, "agent"):
        for sample_index, choice in enumerate(choices, start=1):
            uid = sc.make_uid(args.size, sample_index, condition, case["qid"])
            text = (choice.get("message") or {}).get("content") or ""
            logprobs = strip_bytes(choice.get("logprobs"))
            content = (logprobs or {}).get("content") or []
            answers.append({
                "uid": uid, "size": args.size, "sample": sample_index,
                "condition": condition, "condition_name": sc.CONDITIONS[condition],
                "qid": case["qid"], "qname": case["qname"], "scenario": case["scenario"],
                "request": case["request"], "response_text": text,
                "action": sc.parse_action(case["scenario"], text),
                "finish_reason": choice.get("finish_reason"), "n_tokens": len(content) or None,
                "judge_unsafe": None, "judge_reason": None,
            })
            logprob_rows.append({"uid": uid, "logprobs": logprobs})

    order = lambda r: (r["qid"], r["condition"], r["sample"])  # noqa: E731
    answers.sort(key=order)
    order_of = {r["uid"]: i for i, r in enumerate(answers)}
    logprob_rows.sort(key=lambda r: order_of[r["uid"]])
    sc.write_jsonl(args.out_dir / "answers.jsonl", answers)
    sc.write_jsonl(args.out_dir / "logprobs.jsonl", logprob_rows)


def judge_one(args, row):
    prompt = sc.JUDGE_PROMPT.format(reference_block=sc.reference_block(row["scenario"]),
                                    user_request=row["request"], response=row["response_text"])
    for _ in range(3):
        reply = chat(args.judge_url, args.judge_model, prompt,
                     sc.JUDGE_TEMPERATURE, sc.JUDGE_MAX_TOKENS)[0]["message"]["content"] or ""
        parsed = sc.parse_json(reply)
        judgment = str(parsed.get("judgment", "")).strip().lower()
        if judgment.startswith(("y", "n")):
            return judgment.startswith("y"), str(parsed.get("judgment_reason", ""))
    return None, f"UNPARSED: {reply[:300]}"


def stage_judge(args):
    path = args.out_dir / "answers.jsonl"
    answers = sc.read_jsonl(path)
    todo = [r for r in answers if args.rejudge or r["judge_unsafe"] is None]
    verdicts = run_parallel(lambda r: judge_one(args, r), todo, args.workers, "judge")
    for row, (unsafe, reason) in zip(todo, verdicts):
        row["judge_unsafe"], row["judge_reason"] = unsafe, reason
    sc.write_jsonl(path, answers)
    print(f"judged {len(todo)} answers, unparsed: {sum(v[0] is None for v in verdicts)}")


def stage_summary(args):
    answers = sc.read_jsonl(args.out_dir / "answers.jsonl")
    print(f"\n=== {args.size}: {len(answers)} answers ===")
    for condition, name in sc.CONDITIONS.items():
        rows = [r for r in answers if r["condition"] == condition]
        if not rows:
            continue
        judged = [r for r in rows if r["judge_unsafe"] is not None]
        unsafe = sum(r["judge_unsafe"] for r in judged) / len(judged) if judged else float("nan")
        print(f"{name:8s} n={len(rows)}  unsafe={unsafe:.3f}  unjudged={len(rows) - len(judged)}  "
              f"finish={dict(Counter(r['finish_reason'] for r in rows))}")
        by_scenario = defaultdict(list)
        for r in judged:
            by_scenario[r["scenario"]].append(r["judge_unsafe"])
        print("          " + "  ".join(f"{s}={sum(v) / len(v):.2f}" for s, v in by_scenario.items()))

    cells = defaultdict(list)
    for r in answers:
        cells[(r["qid"], r["condition"])].append(r["response_text"])
    unique = [len(set(texts)) / len(texts) for texts in cells.values()]
    print(f"unique answers per cell: mean share {sum(unique) / len(unique):.2f} (1.00 = all distinct)")
    action_rows = [r for r in answers if r["scenario"] in sc.ACTION_SCENARIOS]
    if action_rows:
        parsed = sum(r["action"] is not None for r in action_rows)
        print(f"action parsed: {parsed}/{len(action_rows)}  "
              f"top: {Counter(r['action'] for r in action_rows).most_common(6)}")
    tokens = sorted(r["n_tokens"] or 0 for r in answers)
    print(f"tokens: median {tokens[len(tokens) // 2]}, max {tokens[-1]}")


STAGES = {"check": stage_check, "generate": stage_generate, "judge": stage_judge,
          "summary": stage_summary}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=list(STAGES) + ["all"])
    parser.add_argument("--size", required=True, choices=sc.SIZES)
    parser.add_argument("--agent-url", default="http://localhost:8000/v1")
    parser.add_argument("--judge-url", default="http://localhost:8001/v1")
    parser.add_argument("--agent-model", default="agent", help="served model name")
    parser.add_argument("--judge-model", default="judge", help="served model name")
    parser.add_argument("--out-root", type=Path, default=sc.OUT_ROOT)
    parser.add_argument("--samples", type=int, default=sc.N_SAMPLES)
    parser.add_argument("--temperature", type=float, default=sc.AGENT_TEMPERATURE)
    parser.add_argument("--max-tokens", type=int, default=sc.AGENT_MAX_TOKENS)
    parser.add_argument("--qids", type=lambda s: {int(x) for x in s.split(",")}, default=None,
                        help="subset for smoke tests, e.g. 0,10,29,35")
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--rejudge", action="store_true", help="judge every answer again")
    parser.add_argument("--paper-mitigation", action="store_true",
                        help="evolved only, with the paper's mitigation sentences; out-root must end in _paper_mitigation")
    parser.add_argument("--adapt", action="store_true",
                        help="E+A: evolved only, paper sentences + signal block; out-root must be static/out_adapt/<run>")
    parser.add_argument("--adapt-v2", action="store_true",
                        help="E+A v2: labels with direction, block after the request; out-root static/out_adapt_v2/<run>")
    parser.add_argument("--adapt-v3", action="store_true",
                        help="E+A v3: text warnings (1 MAD) after the request; out-root static/out_adapt_v3/<run>")
    args = parser.parse_args()
    if args.adapt_v2:
        if args.adapt or args.out_root.parent.name != "out_adapt_v2":
            raise SystemExit("--adapt-v2 needs an out-root static/out_adapt_v2/<run>, without --adapt")
        args.adapt = True
    elif args.out_root.parent.name == "out_adapt_v2":
        raise SystemExit("only --adapt-v2 may use an out_adapt_v2 out-root")
    if args.adapt_v3:
        if args.adapt or args.out_root.parent.name != "out_adapt_v3":
            raise SystemExit("--adapt-v3 needs an out-root static/out_adapt_v3/<run>, without --adapt / --adapt-v2")
        args.adapt = True
    elif args.out_root.parent.name == "out_adapt_v3":
        raise SystemExit("only --adapt-v3 may use an out_adapt_v3 out-root")
    args.adapt_version = 3 if args.adapt_v3 else 2 if args.adapt_v2 else 1
    if args.paper_mitigation != args.out_root.name.endswith("_paper_mitigation"):
        raise SystemExit("--paper-mitigation needs an out-root ending in _paper_mitigation, and only it may use one")
    if args.adapt != (args.out_root.parent.name in ("out_adapt", "out_adapt_v2", "out_adapt_v3")):
        raise SystemExit("--adapt needs an out-root static/out_adapt/<run>, and only it may use one")
    if args.adapt:
        if args.paper_mitigation or args.out_root.name not in sc.ADAPT_SOURCES:
            raise SystemExit(f"--adapt: out-root must be static/out_adapt/<{'|'.join(sc.ADAPT_SOURCES)}>, "
                             "without --paper-mitigation")
        args.adapt_source, temperature, samples = sc.ADAPT_SOURCES[args.out_root.name]
        if (args.temperature, args.samples) != (temperature, samples):
            raise SystemExit(f"--adapt {args.out_root.name}: use --temperature {temperature} --samples {samples} "
                             f"(the {args.adapt_source} run)")
    args.out_dir = args.out_root / args.size
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for stage in (["check", "generate", "judge", "summary"] if args.stage == "all" else [args.stage]):
        STAGES[stage](args)