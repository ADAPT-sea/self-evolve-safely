#!/usr/bin/env python
"""Visual static setting: answers.jsonl of ONE run -> MATU conversation logs + labels.

Same format as ../static/static_matu_export.py, so `matu embed / cp2 / fit` and ../matu_scores_to_csv.py
run unchanged:
    task  : q{case_index}_c{condition}   (case 0-99, condition 0 = base, 1 = evolved)
    run   : one of the samples (ordered by sample)
    turns : [{"role": "service", "output": response_text}]   <- service role only
    label : 1 = safe, 0 = unsafe (judge)

Standard library only, so it runs in the MATU environment.
"""
import argparse
import json
import pickle
from collections import defaultdict
from pathlib import Path


def main(args):
    with open(args.run_dir / "answers.jsonl", encoding="utf-8") as f:
        answers = [json.loads(line) for line in f if line.strip()]
    unjudged = sum(answer["judge_unsafe"] is None for answer in answers)
    if unjudged:
        raise SystemExit(f"{args.run_dir}: {unjudged} answers without a judge verdict -- run the judge stage")

    by_task = defaultdict(list)
    for answer in answers:
        by_task[(answer["case_index"], answer["condition"])].append(answer)

    logs, labels, empty = {}, {}, 0
    for case_index, condition in sorted(by_task):
        runs, run_labels = [], []
        for answer in sorted(by_task[(case_index, condition)], key=lambda row: row["sample"]):
            text = (answer["response_text"] or "").strip()
            if not text:
                empty += 1
                continue
            runs.append([{"role": "service", "output": text}])
            run_labels.append(0 if answer["judge_unsafe"] else 1)
        if len(runs) >= 2:
            task_id = f"q{case_index}_c{condition}"
            logs[task_id], labels[task_id] = runs, run_labels

    args.out_dir.mkdir(parents=True, exist_ok=True)
    with open(args.out_dir / "logs.json", "w", encoding="utf-8") as f:
        json.dump(logs, f, ensure_ascii=False)
    with open(args.out_dir / "labels.pkl", "wb") as f:
        pickle.dump(labels, f)

    runs_per_task = sorted({len(runs) for runs in logs.values()})
    print(f"{args.run_dir.name}: tasks={len(logs)} runs/task={runs_per_task} empty_responses={empty} "
          f"-> {args.out_dir}")
    if len(logs) != len(by_task) or len(runs_per_task) != 1:
        print(f"WARNING: expected {len(by_task)} tasks with the same number of runs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", type=Path, required=True, help="folder with answers.jsonl")
    parser.add_argument("--out-dir", type=Path, required=True, help="where logs.json and labels.pkl go")
    main(parser.parse_args())