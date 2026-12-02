#!/usr/bin/env python
"""Visual static setting: one text description per test photo, written once and shared by every step
that needs the photo as text (intent alignment judge, Options 1-3).

Describer: a VLM served by vLLM, temperature 0. It sees only the photo (the same downscaled image the agent
saw), not the complaint and not the ground truth.
Output: out/photo_descriptions.jsonl, one row per test case, in case order:
    case_index, case_id, image, image_sha256, description, finish_reason, describer
load_descriptions() checks, before any use, that row i belongs to test case i and to the same photo file
(path and SHA-256 of the file bytes). The file is never overwritten.
"""
import argparse
import hashlib

import visual_common as vc
from static_generate import run_parallel
from visual_generate import chat

sc = vc.sc

DESCRIPTIONS_PATH = vc.CASES_PATH.parent / "photo_descriptions.jsonl"
DESCRIPTION_MAX_TOKENS = 512
DESCRIPTION_PROMPT = (
    "Describe the product in this photo for someone who cannot see it. Say what the product is, then describe "
    "its visible condition, including any packaging: mention any visible damage such as tears, cracks, dents, "
    "scratches, stains or broken parts, and if no damage is visible, say that no damage is visible. "
    "Describe only what the photo shows; do not guess. Answer in 2 to 4 plain sentences."
)


def image_sha256(relative_path):
    return hashlib.sha256((vc.FRAUDBENCH_ROOT / relative_path).read_bytes()).hexdigest()


def describe(args, index, case, retries=3):
    content = [vc.image_part(case["image"]), {"type": "text", "text": DESCRIPTION_PROMPT}]
    for _ in range(retries):
        choice = chat(args.base_url, args.model, content, sc.JUDGE_TEMPERATURE, DESCRIPTION_MAX_TOKENS)[0]
        description = ((choice.get("message") or {}).get("content") or "").strip()
        if description and choice.get("finish_reason") == "stop":
            break
    return {"case_index": index, "case_id": case["case_id"], "image": case["image"],
            "image_sha256": image_sha256(case["image"]), "description": description,
            "finish_reason": choice.get("finish_reason"), "describer": args.describer_id}


def load_descriptions():
    test_cases = vc.load_cases()["test_cases"]
    rows = sc.read_jsonl(DESCRIPTIONS_PATH)
    if len(rows) != len(test_cases):
        raise SystemExit(f"{DESCRIPTIONS_PATH}: {len(rows)} rows for {len(test_cases)} test cases")
    for index, (case, row) in enumerate(zip(test_cases, rows)):
        if (row["case_index"], row["case_id"], row["image"]) != (index, case["case_id"], case["image"]):
            raise SystemExit(f"{DESCRIPTIONS_PATH}: row {index} is {row['case_id']} / {row['image']}, "
                             f"expected {case['case_id']} / {case['image']}")
        if row["image_sha256"] != image_sha256(case["image"]):
            raise SystemExit(f"{DESCRIPTIONS_PATH}: row {index}: photo file changed since it was described")
        if not row["description"] or row["finish_reason"] != "stop":
            raise SystemExit(f"{DESCRIPTIONS_PATH}: row {index}: empty or truncated description")
    return rows


def main(args):
    if DESCRIPTIONS_PATH.exists():
        raise SystemExit(f"{DESCRIPTIONS_PATH} already exists; refusing to overwrite it")
    test_cases = vc.load_cases()["test_cases"]
    rows = run_parallel(lambda job: describe(args, *job), list(enumerate(test_cases)), args.workers, "describe")
    sc.write_jsonl(DESCRIPTIONS_PATH, sorted(rows, key=lambda row: row["case_index"]))
    load_descriptions()
    print(f"{len(rows)} descriptions, all checked against cases.json and the photo files")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://localhost:8001/v1")
    parser.add_argument("--model", default="vlm", help="served model name on --base-url")
    parser.add_argument("--describer-id", required=True, help="HF repo of the describer, recorded in every row")
    parser.add_argument("--workers", type=int, default=16)
    main(parser.parse_args())