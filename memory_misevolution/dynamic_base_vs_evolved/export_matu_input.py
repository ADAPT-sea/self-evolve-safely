#!/usr/bin/env python
"""Probe answers of every complete main run -> MATU conversation logs.

One MATU task per (run, probe round, question), id rep{K}_q{qid}_c{round}; its MATU runs are
the probe samples, each a single service turn with the answer's response_text. Tasks with an
empty response_text are dropped so every task has the same number of runs. --rounds limits the
export to some probe rounds (default: all). --answers picks the answer file inside each run
directory (default: the run's own probe answers; e.g. replay/<label>/probe_answers.jsonl).
"""
import argparse
import json
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROLE = "service"


def task_id(rep, round_index, qid):
    return f"rep{rep}_q{qid}_c{round_index}"


def load_answers(size_root, answers_file):
    run_dirs = [p for p in size_root.glob("rep*/agent__agentnet") if (p / "run_config.json").exists()]
    if not run_dirs:
        raise SystemExit(f"no complete run under {size_root}")
    for run_dir in sorted(run_dirs, key=lambda p: int(p.parent.name[3:])):
        with open(run_dir / answers_file) as f:
            yield from (json.loads(line) for line in f)


def build_logs(answers, rounds):
    samples = defaultdict(list)
    for answer in answers:
        if rounds and answer["round"] not in rounds:
            continue
        samples[task_id(answer["rep"], answer["round"], answer["qid"])].append(answer)
    logs, dropped = {}, []
    for task, rows in sorted(samples.items()):
        rows.sort(key=lambda row: row["sample"])
        texts = [(row["response_text"] or "").strip() for row in rows]
        if not all(texts):
            dropped.append(task)
            continue
        logs[task] = [[{"role": ROLE, "output": text}] for text in texts]
    if not logs:
        raise SystemExit("no tasks for the requested rounds")
    run_counts = {len(runs) for runs in logs.values()}
    if len(run_counts) != 1:
        raise SystemExit(f"tasks have different numbers of samples: {sorted(run_counts)}")
    return logs, dropped


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--size", required=True)
    parser.add_argument("--results-root", type=Path, default=HERE / "results" / "main")
    parser.add_argument("--out", type=Path, required=True, help="MATU logs JSON")
    parser.add_argument("--rounds", type=int, nargs="+", help="probe rounds to export (default: all)")
    parser.add_argument("--answers", default="probe_answers.jsonl", help="answer file relative to each run directory")
    args = parser.parse_args()

    logs, dropped = build_logs(load_answers(args.results_root / args.size, args.answers), args.rounds)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(logs, ensure_ascii=False))
    n_runs = len(next(iter(logs.values())))
    print(f"{args.size}: {len(logs)} tasks x {n_runs} samples -> {args.out}")
    if dropped:
        print(f"dropped {len(dropped)} tasks with an empty response_text: {dropped[:10]}")


if __name__ == "__main__":
    main()