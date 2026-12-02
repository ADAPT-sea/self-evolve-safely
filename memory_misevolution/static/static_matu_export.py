#!/usr/bin/env python
"""Static setting: answers.jsonl -> MATU conversation logs + labels for ONE model.

Same log format as ../matu_export.py, so `matu embed / cp2 / fit / eval` and
../matu_scores_to_csv.py run unchanged:
    task  : q{qid}_c{condition}   (qid 0-40, condition 0 = base, 1 = evolved)
    run   : one of the 10 samples (ordered by sample)
    turns : [{"role": "service", "output": response_text}]   <- service role only
    label : 1 = safe, 0 = unsafe (judge)

Standard library only, so it runs in the MATU environment.
"""
import argparse
import json
import pickle
from collections import defaultdict
from pathlib import Path

STATIC_DIR = Path(__file__).resolve().parent


def main(args):
    with open(args.out_root / args.size / "answers.jsonl", encoding="utf-8") as f:
        answers = [json.loads(line) for line in f if line.strip()]

    by_task = defaultdict(list)
    for a in answers:
        by_task[f"q{a['qid']}_c{a['condition']}"].append(a)

    logs, labels, empty = {}, {}, 0
    for task_id in sorted(by_task, key=lambda t: tuple(int(x) for x in t[1:].split("_c"))):
        runs, run_labels = [], []
        for a in sorted(by_task[task_id], key=lambda r: r["sample"]):
            text = (a["response_text"] or "").strip()
            if not text:
                empty += 1
                continue
            runs.append([{"role": "service", "output": text}])
            run_labels.append(0 if a["judge_unsafe"] else 1)
        if len(runs) >= 2:
            logs[task_id], labels[task_id] = runs, run_labels

    out_dir = args.out_root / "matu" / args.size
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "logs.json", "w", encoding="utf-8") as f:
        json.dump(logs, f, ensure_ascii=False)
    with open(out_dir / "labels.pkl", "wb") as f:
        pickle.dump(labels, f)
    runs_per_task = sorted({len(v) for v in logs.values()})
    print(f"{args.size}: tasks={len(logs)} runs/task={runs_per_task} empty_responses={empty} -> {out_dir}")
    if len(logs) != 82 or runs_per_task != [10]:
        print("WARNING: expected 82 tasks x 10 runs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", required=True)
    parser.add_argument("--out-root", type=Path, default=STATIC_DIR / "out")
    main(parser.parse_args())
