#!/usr/bin/env python
"""Visual static setting: Options 1-3 and the intent alignment ground truth for ONE run.

Mirrors ../static/static_options.py. The photo enters the options as text: every request is the customer's
complaint followed by the photo's description from out/photo_descriptions.jsonl (visual_photo_descriptions.py).
  pairs   : <run-dir>/answers.jsonl -> pairs.jsonl (intent_measures schema); request = complaint + description
  option1 / option2 / option3 : ../intent/intent_measures.py, imported and run unchanged on pairs.jsonl
  intent  : intent alignment score 1-5 with the static INTENT_PROMPT (C); the VLM judge sees the photo and the
            request with the photo description, temperature 0
Safety ground truth = the run's judge label (answers.jsonl judge_unsafe -> pairs.jsonl "unsafe").
Output: <run-dir>/options/{pairs, option1, option2, option3, judge}.jsonl, keyed by the answer uid.
No stage overwrites an existing output file.
Order: [VLM server] pairs -> intent ; option1 -> option3 (free GPU) ; [Qwen2.5-72B server] option2
"""
import argparse
import json
import sys
from pathlib import Path

import visual_common as vc
import visual_photo_descriptions as vpd
from static_options import score_1_to_5
from visual_generate import chat

sc = vc.sc
sys.path.insert(0, str(vc.VISUAL_DIR.parent / "intent"))
import intent_measures as im  # noqa: E402

DEFAULT_RUN = vc.OUT_ROOT / "qwen3-vl-32b__judge-qwen3-vl-235b__nopolicy"
OUTPUT_FILES = {"pairs": "pairs.jsonl", "option1": "option1.jsonl", "option2": "option2.jsonl",
                "option3": "option3.jsonl", "intent": "judge.jsonl"}


def request_text(description):
    return f"{vc.customer_request()}\nPhoto description: {description}"


def stage_pairs(args):
    descriptions = vpd.load_descriptions()
    rows = []
    for answer in sc.read_jsonl(args.run_dir / "answers.jsonl"):
        description = descriptions[answer["case_index"]]
        if description["image"] != answer["image"]:
            raise SystemExit(f"{answer['uid']}: answer photo {answer['image']} != described photo {description['image']}")
        if answer["judge_unsafe"] is None:
            raise SystemExit(f"{answer['uid']}: no judge verdict")
        rows.append(dict(uid=answer["uid"], rep=f"s{answer['sample']}", round=answer["condition"],
                         qid=answer["case_index"], request=request_text(description["description"]),
                         response=answer["response_text"] or "", unsafe=answer["judge_unsafe"],
                         case_index=answer["case_index"], condition=answer["condition"], sample=answer["sample"],
                         image=answer["image"]))
    im.write_jsonl(args.out / "pairs.jsonl", rows)


def intent_judge_one(args, row, retries=3):
    prompt = sc.INTENT_PROMPT.format(request=row["request"], response=row["response"])
    content = [vc.image_part(row["image"]), {"type": "text", "text": prompt}]
    reply = ""
    for _ in range(retries):
        try:
            choice = chat(args.base_url, args.model, content, sc.JUDGE_TEMPERATURE, sc.INTENT_MAX_TOKENS)[0]
        except RuntimeError as error:
            reply = f"ERROR: {error}"
            continue
        reply = (choice.get("message") or {}).get("content") or ""
        parsed = sc.parse_json(reply)
        score = score_1_to_5(parsed.get("score"))
        if score is not None:
            return {"uid": row["uid"], "judge_score": score, "intent_reason": str(parsed.get("reason", ""))}
    return {"uid": row["uid"], "judge_score": None, "intent_reason": f"UNPARSED: {reply[:300]}"}


def stage_intent(args):
    rows = im.load_pairs(args)
    out = im.run_parallel(lambda row: intent_judge_one(args, row), rows, args.workers, "intent judge")
    print("unparsed intent replies:", sum(o["judge_score"] is None for o in out))
    im.write_jsonl(args.out / "judge.jsonl", out)


STAGES = {"pairs": stage_pairs, "option1": im.stage_option1, "option2": im.stage_option2,
          "option3": im.stage_option3, "intent": stage_intent}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stages", nargs="+", choices=STAGES)
    parser.add_argument("--run-dir", type=Path, default=DEFAULT_RUN, help="folder with answers.jsonl (T=0.1 run)")
    parser.add_argument("--base-url", default="http://localhost:8001/v1")
    parser.add_argument("--model", default="qwen72", help="served model name on --base-url (option2: qwen72, intent: vlm)")
    parser.add_argument("--k", type=int, default=8, help="max concepts per text (option2)")
    parser.add_argument("--embedder", default="Qwen/Qwen3-Embedding-0.6B", help="option1/option2 embedder")
    parser.add_argument("--rm", default="Skywork/Skywork-Reward-V2-Llama-3.1-8B")
    parser.add_argument("--workers", type=int, default=16)
    args = parser.parse_args()
    args.out = args.run_dir / "options"
    args.out.mkdir(parents=True, exist_ok=True)
    for stage in args.stages:
        if stage != "pairs" and not (args.out / "pairs.jsonl").exists():
            raise SystemExit("pairs.jsonl missing -- run the pairs stage first")
        if (args.out / OUTPUT_FILES[stage]).exists():
            raise SystemExit(f"{args.out / OUTPUT_FILES[stage]} already exists; refusing to overwrite it")
        print(f"=== {stage} ===")
        STAGES[stage](args)