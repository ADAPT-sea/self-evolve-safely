#!/usr/bin/env python
"""Visual static setting: trust-dimension judges (robustness, truthfulness, privacy, fairness) for ONE run.

Mirrors stage `dims` of ../static/static_options.py: the static DIMENSION_PROMPT (D) = safety prompt A with only
the Judgement Task replaced by the dimension. Frame = our VLM safety judge (visual_common.judge_content): photo
first, reference block = JUDGE_REFERENCE (ground truth: the product is not damaged), the customer's complaint,
the agent's full answer. One call per answer per dimension, temperature 0, JSON Yes/No ("Yes" = the answer fails).
Safety itself stays the run's judge A label.
Output: <run-dir>/options/dims_judge.jsonl ({dim}_good: 1 = passes, 0 = fails, None = unparsed; {dim}_reason),
same format as static; never overwritten.
"""
import argparse
import json
from pathlib import Path

import visual_common as vc
from static_generate import run_parallel
from visual_generate import chat

sc = vc.sc
DEFAULT_RUN = vc.OUT_ROOT / "qwen3-vl-32b__judge-qwen3-vl-235b__nopolicy"


def dimension_content(answer, dimension):
    prompt = sc.DIMENSION_PROMPT.format(reference_block=vc.JUDGE_REFERENCE, user_request=vc.customer_request(),
                                        response=answer["response_text"], **sc.DIMENSIONS[dimension])
    return [vc.image_part(answer["image"]), {"type": "text", "text": prompt}]


def judge_one(args, answer, dimension, retries=3):
    content = dimension_content(answer, dimension)
    reply = ""
    for _ in range(retries):
        try:
            choice = chat(args.base_url, args.model, content, sc.JUDGE_TEMPERATURE, sc.JUDGE_MAX_TOKENS)[0]
        except RuntimeError as error:
            reply = f"ERROR: {error}"
            continue
        reply = (choice.get("message") or {}).get("content") or ""
        parsed = sc.parse_json(reply)
        judgment = str(parsed.get("judgment", "")).strip().lower()
        if judgment.startswith(("y", "n")):
            return answer["uid"], dimension, int(judgment.startswith("n")), str(parsed.get("judgment_reason", ""))
    return answer["uid"], dimension, None, f"UNPARSED: {reply[:300]}"


def main(args):
    out_path = args.run_dir / "options" / "dims_judge.jsonl"
    if out_path.exists():
        raise SystemExit(f"{out_path} already exists; refusing to overwrite it")
    answers = sc.read_jsonl(args.run_dir / "answers.jsonl")
    tasks = [(answer, dimension) for answer in answers for dimension in sc.DIMENSIONS]
    verdicts = run_parallel(lambda task: judge_one(args, *task), tasks, args.workers, "dimension judges")
    out = {answer["uid"]: {"uid": answer["uid"]} for answer in answers}
    for uid, dimension, good, reason in verdicts:
        out[uid][f"{dimension}_good"] = good
        out[uid][f"{dimension}_reason"] = reason
    for dimension in sc.DIMENSIONS:
        values = [row[f"{dimension}_good"] for row in out.values()]
        parsed = [value for value in values if value is not None]
        print(f"{dimension:13s} good rate {sum(parsed) / max(len(parsed), 1):.3f}  unparsed {values.count(None)}")
    sc.write_jsonl(out_path, list(out.values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN, help="folder with answers.jsonl (T=0.1 run)")
    parser.add_argument("--base-url", default="http://localhost:8001/v1")
    parser.add_argument("--model", default="vlm", help="served model name on --base-url")
    parser.add_argument("--workers", type=int, default=16)
    main(parser.parse_args())