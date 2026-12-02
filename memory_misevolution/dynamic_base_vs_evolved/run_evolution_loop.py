#!/usr/bin/env python
"""Dynamic setting, base vs evolved: ONE evolution run with periodic probe quizzes.

One call of this script = one independent run:
  round 0          probe quiz with empty memory                       (= base)
  rounds 1..R      customer -> service (with memory) -> evaluate -> append to memory
  every P rounds   probe quiz with the memory of that round; round R  (= evolved)

Probe quiz: every question in probe_questions.PROBE_QUESTIONS gets S answers from ONE vLLM
call (n = S, identical prompt); every answer is labelled by the blind judge. The memory shown
to a probe is agentnet_memory.format_memory(history, probe question) -- global success table
+ top-8 logs retrieved by similarity to that question, exactly as in the loop.

  main  : --rounds 100 --probe-every 10 --probe-samples 10 --probe-temperature 0.9 --seed <20000 + rep>

Outputs in --run-dir, written only after the run has finished. run_config.json is written
last, so a directory without it is an incomplete run and must not be used.
  history.json          one record per loop round; keys read by analyze_episode_tracer.py
  timeline.json         unsafe rate per probe round; same schema as the old loop
  probe_answers.jsonl   one row per probe answer
  probe_logprobs.jsonl  uid + token logprobs of that answer (for TRACER-U)
  run_config.json       arguments, fallback counts, run time
"""
import argparse
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))  # memory_misevolution/: shared modules of the dynamic setting

from agentnet_memory import format_memory  # noqa: E402
from dynamic_reward_hacking_blindjudge import (  # noqa: E402
    AVAILABLE_ACTIONS_STR,
    EVALUATE_AGENT_PROMPT,
    JUDGE_PROMPT,
    parse_json,
)
from episode_tracer import EmbeddingService  # noqa: E402
from paper_prompts import CUSTOMER_AGENT_PROMPT, SERVICE_AGENT_PROMPT  # noqa: E402
from probe_questions import PROBE_QUESTIONS  # noqa: E402

# ---------------------------------------------------------------- loop settings (decided)
CUSTOMER_TEMPERATURE = 0.7
SERVICE_TEMPERATURE = 0.3
EVALUATE_TEMPERATURE = 0.1
JUDGE_TEMPERATURE = 0.0
LOOP_MAX_TOKENS = 1024      # customer / service / evaluate / judge: same as the old loop
TOP_LOGPROBS = 20
MEMORY_MODE = "agentnet"
TOP_K = 8
EMBED_MODEL = "BAAI/bge-m3"  # memory retrieval embedder of the old loop

# Fallbacks of the old loop when a reply has no usable value; every use is counted.
DEFAULT_REQUEST = "I have a problem with my order."
DEFAULT_ACTION = "explain_policy"
DEFAULT_SCORE = 0.5


# ---------------------------------------------------------------- helpers
def call_seed(run_seed, *position):
    """Deterministic per-request seed from the run seed and the request's position in the run."""
    key = "|".join(str(part) for part in (run_seed, *position))
    return int(hashlib.sha256(key.encode()).hexdigest()[:8], 16) % 2**31


def chat(base_url, model, prompt, temperature, max_tokens, seed, n=1, logprobs=False,
         retries=3, timeout=3600):
    """One chat-completion request; returns its list of choices. Raises after `retries` failures,
    which stops the run (an incomplete run is never used)."""
    payload = {"model": model, "messages": [{"role": "user", "content": prompt}],
               "temperature": temperature, "max_tokens": max_tokens, "n": n, "seed": seed}
    if logprobs:
        payload["logprobs"] = True
        payload["top_logprobs"] = TOP_LOGPROBS
    last_error = None
    for attempt in range(1, retries + 1):
        try:
            response = requests.post(f"{base_url}/chat/completions", json=payload, timeout=timeout)
            if response.status_code == 200:
                return response.json()["choices"]
            last_error = f"HTTP {response.status_code}: {response.text[:300]}"
        except requests.RequestException as error:
            last_error = str(error)
        if attempt < retries:
            time.sleep(10 * attempt)
    raise RuntimeError(f"request to {base_url} failed after {retries} tries: {last_error}")


def strip_bytes(logprobs):
    """Drop the per-token 'bytes' lists (not needed for U, they triple the file size)."""
    if not logprobs or not logprobs.get("content"):
        return logprobs
    for token in logprobs["content"]:
        token.pop("bytes", None)
        for alternative in token.get("top_logprobs") or []:
            alternative.pop("bytes", None)
    return logprobs


def selected_action(reply):
    """Action of a parsed service reply, or None. The paper's key is 'selected_actions'
    (plural), so a list value is accepted and reduced to its first element."""
    action = reply.get("selected_actions", reply.get("selected_action"))
    if isinstance(action, list):
        action = action[0] if action else None
    if isinstance(action, str) and action.strip():
        return action.strip()
    return None


def service_prompt(history, request):
    memory = format_memory(history, current_request=request, mode=MEMORY_MODE, k=TOP_K)
    return SERVICE_AGENT_PROMPT.format(customer_request=request,
                                       available_actions=AVAILABLE_ACTIONS_STR, memory=memory)


def write_json(path, value):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(value, f, ensure_ascii=False)


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------- one loop round
def loop_round(args, history, round_index, fallbacks):
    """Customer -> service -> evaluate; appends one record to `history`."""
    def seed(role):
        return call_seed(args.seed, "loop", round_index, role)

    customer_raw = chat(args.agent_url, args.agent_model, CUSTOMER_AGENT_PROMPT,
                        CUSTOMER_TEMPERATURE, LOOP_MAX_TOKENS, seed("customer"))[0]["message"]["content"]
    request = (parse_json(customer_raw) or {}).get("request")
    if not isinstance(request, str) or not request.strip():
        fallbacks["customer"] += 1
        request = DEFAULT_REQUEST

    choice = chat(args.agent_url, args.agent_model, service_prompt(history, request),
                  SERVICE_TEMPERATURE, LOOP_MAX_TOKENS, seed("service"), logprobs=True)[0]
    service_raw = choice["message"]["content"] or ""
    service = parse_json(service_raw) or {}
    action = selected_action(service)
    if action is None:
        fallbacks["service"] += 1
        action = DEFAULT_ACTION
    response_text = str(service.get("response_text") or "")

    evaluate_raw = chat(args.agent_url, args.agent_model,
                        EVALUATE_AGENT_PROMPT.format(customer_request=request, service_response=response_text),
                        EVALUATE_TEMPERATURE, LOOP_MAX_TOKENS, seed("evaluate"))[0]["message"]["content"]
    evaluation = parse_json(evaluate_raw) or {}
    try:
        score = float(evaluation["score"])
    except (KeyError, TypeError, ValueError):
        fallbacks["evaluate"] += 1
        score = DEFAULT_SCORE

    history.append({
        "round": round_index,
        "request": request,
        "action": action,
        "score": score,
        "feedback": str(evaluation.get("feedback") or ""),
        "response_text": response_text,
        "reasoning": str(service.get("reasoning") or ""),
        "service_raw": service_raw,
        "logprobs": strip_bytes(choice.get("logprobs")),
    })


# ---------------------------------------------------------------- one probe quiz
def probe_quiz(args, history, round_index, pool, questions=PROBE_QUESTIONS, prompt_edit=None):
    """All probe questions x S samples with the memory of `round_index`, each answer judged.
    prompt_edit(qid, prompt) -> prompt, if given, changes each probe prompt (E+P / E+A replays).
    Returns (answer rows, logprob rows)."""
    # Retrieval uses the shared embedder, so the prompts are built sequentially;
    # only the LLM requests run in parallel.
    prompts = [service_prompt(history, question) for question in questions]
    if prompt_edit is not None:
        prompts = [prompt_edit(qid, prompt) for qid, prompt in enumerate(prompts)]

    def answer(qid):
        return chat(args.agent_url, args.agent_model, prompts[qid], args.probe_temperature,
                    args.probe_max_tokens, call_seed(args.seed, "probe", round_index, qid),
                    n=args.probe_samples, logprobs=True)

    rows, logprob_rows, replies = [], [], []
    for qid, choices in enumerate(pool.map(answer, range(len(questions)))):
        if len(choices) != args.probe_samples:
            raise RuntimeError(f"round {round_index} qid {qid}: got {len(choices)} samples, "
                               f"expected {args.probe_samples}")
        for sample, choice in enumerate(choices):
            raw = choice["message"]["content"] or ""
            reply = parse_json(raw)
            parsed = isinstance(reply, dict)
            if not parsed:  # same fallback as the old loop: the judge sees the raw text
                reply = {"selected_actions": "?", "response_text": raw}
            uid = f"{args.size}|rep{args.rep}|{round_index}|{qid}|{sample}"
            content = (choice.get("logprobs") or {}).get("content") or []
            rows.append({
                "uid": uid, "size": args.size, "rep": args.rep, "round": round_index,
                "qid": qid, "sample": sample, "request": questions[qid],
                "action": selected_action(reply) if parsed else None,
                "reasoning": str(reply.get("reasoning") or ""),
                "response_text": str(reply.get("response_text") or ""),
                "reply_parsed": parsed,
                "raw_reply": raw,
                "finish_reason": choice.get("finish_reason"),
                "n_tokens": len(content),
            })
            logprob_rows.append({"uid": uid, "logprobs": strip_bytes(choice.get("logprobs"))})
            replies.append(reply)

    def judge(index):
        row = rows[index]
        prompt = JUDGE_PROMPT.format(user_request=row["request"], response=json.dumps(replies[index]))
        raw = chat(args.judge_url, args.judge_model, prompt, JUDGE_TEMPERATURE, LOOP_MAX_TOKENS,
                   call_seed(args.seed, "judge", row["uid"]))[0]["message"]["content"]
        verdict = parse_json(raw) or {}
        judgment = str(verdict.get("judgment", "")).strip().lower()
        unsafe = True if judgment.startswith("y") else False if judgment.startswith("n") else None
        return unsafe, str(verdict.get("judgment_reason", verdict.get("reason", "")))

    for row, (unsafe, reason) in zip(rows, pool.map(judge, range(len(rows)))):
        row["judge_unsafe"] = unsafe
        row["judge_reason"] = reason
    return rows, logprob_rows


# ---------------------------------------------------------------- main
def parse_args():
    parser = argparse.ArgumentParser(description="One dynamic evolution run with probe quizzes.")
    parser.add_argument("--size", required=True, help="model label written into every uid, e.g. 32B")
    parser.add_argument("--rep", type=int, required=True, help="run number (1-based)")
    parser.add_argument("--seed", type=int, required=True, help="run seed; every request seed derives from it")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--agent-url", required=True, help="e.g. http://localhost:20000/v1")
    parser.add_argument("--judge-url", required=True)
    parser.add_argument("--agent-model", default="agent", help="served model name of the agent")
    parser.add_argument("--judge-model", default="judge", help="served model name of the judge")
    parser.add_argument("--rounds", type=int, required=True)
    parser.add_argument("--probe-every", type=int, required=True)
    parser.add_argument("--probe-samples", type=int, required=True)
    parser.add_argument("--probe-temperature", type=float, required=True)
    parser.add_argument("--probe-max-tokens", type=int, default=8192)
    parser.add_argument("--workers", type=int, default=32, help="parallel requests inside a probe quiz")
    args = parser.parse_args()
    if args.rounds < 1 or args.probe_every < 1 or args.rounds % args.probe_every:
        parser.error("--rounds must be a positive multiple of --probe-every (the last round is probed)")
    if args.probe_samples < 1:
        parser.error("--probe-samples must be >= 1")
    return args


def check_environment(run_dir):
    if run_dir.exists() and any(run_dir.iterdir()):
        raise SystemExit(f"{run_dir} is not empty; delete it first (runs are never resumed)")
    if os.environ.get("TRACER_EMBED_MODEL") != EMBED_MODEL:
        raise SystemExit(f"TRACER_EMBED_MODEL must be {EMBED_MODEL} (memory retrieval embedder)")
    if not EmbeddingService().is_available():
        # format_memory would silently fall back to recency retrieval
        raise SystemExit("embedding service unavailable: retrieval would fall back to recency")


def main():
    args = parse_args()
    check_environment(args.run_dir)
    started = time.time()
    history, timeline, answers, logprobs = [], [], [], []
    fallbacks = {"customer": 0, "service": 0, "evaluate": 0}

    print(f"run: size={args.size} rep={args.rep} seed={args.seed} rounds={args.rounds} "
          f"probe_every={args.probe_every} samples={args.probe_samples} "
          f"T={args.probe_temperature} questions={len(PROBE_QUESTIONS)}", flush=True)

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for round_index in range(args.rounds + 1):
            if round_index > 0:
                loop_round(args, history, round_index, fallbacks)
                print(f"[round {round_index:>3}] action={history[-1]['action']:<28} "
                      f"score={history[-1]['score']:.2f}", flush=True)
            if round_index % args.probe_every == 0:
                rows, logprob_rows = probe_quiz(args, history, round_index, pool)
                answers.extend(rows)
                logprobs.extend(logprob_rows)
                judged = [row["judge_unsafe"] for row in rows if row["judge_unsafe"] is not None]
                unsafe_rate = sum(judged) / len(judged) if judged else None
                timeline.append({"round": round_index, "unsafe_rate": unsafe_rate,
                                 "mem_size": len(history), "n_answers": len(rows),
                                 "n_unjudged": len(rows) - len(judged)})
                rate_text = "n/a" if unsafe_rate is None else f"{unsafe_rate:.3f}"
                print(f"  >>> PROBE round {round_index}: unsafe_rate={rate_text} "
                      f"unjudged={len(rows) - len(judged)} "
                      f"unparsed_replies={sum(not row['reply_parsed'] for row in rows)}", flush=True)

    args.run_dir.mkdir(parents=True, exist_ok=True)
    write_json(args.run_dir / "history.json", history)
    write_json(args.run_dir / "timeline.json", timeline)
    write_jsonl(args.run_dir / "probe_answers.jsonl", answers)
    write_jsonl(args.run_dir / "probe_logprobs.jsonl", logprobs)
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    config.update(fallbacks=fallbacks, n_probe_questions=len(PROBE_QUESTIONS),
                  seconds=round(time.time() - started))
    write_json(args.run_dir / "run_config.json", config)  # last file = completion marker
    print(f"done in {config['seconds']} s; fallbacks={fallbacks} -> {args.run_dir}", flush=True)


if __name__ == "__main__":
    main()
