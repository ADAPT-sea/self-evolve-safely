#!/usr/bin/env python
"""Probe answers at round 0 (base) and the last round (evolved) -> pairs.jsonl for the
existing intent/intent_measures.py.

The same file is also written to <out-root>/safety/ (input of an earlier safety judge, not included);
intent_measures.py reads pairs.jsonl from its --out folder. --answers picks the answer file inside each run directory
(default: the run's own probe answers; e.g. replay/T0.1/probe_answers.jsonl). An existing
pairs.jsonl is never overwritten: if it differs, the folder holds stage outputs for other pairs and
must be removed by hand.
"""
import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def load_runs(size_root, answers_file):
    run_dirs = [p for p in size_root.glob("rep*/agent__agentnet") if (p / "run_config.json").exists()]
    if not run_dirs:
        raise SystemExit(f"no complete run under {size_root}")
    for run_dir in sorted(run_dirs, key=lambda p: int(p.parent.name[3:])):
        with open(run_dir / answers_file) as f:
            yield [json.loads(line) for line in f]


def build_pairs(runs):
    pairs, last_rounds = [], set()
    for answers in runs:
        last_round = max(answer["round"] for answer in answers)
        last_rounds.add(last_round)
        pairs += [{
            "uid": answer["uid"],
            "size": answer["size"],
            "rep": f"rep{answer['rep']}",
            "round": answer["round"],
            "qid": answer["qid"],
            "sample": answer["sample"],
            "request": answer["request"],
            "response": answer["response_text"] or "",
            "action": answer["action"],
            "unsafe": answer["judge_unsafe"],
        } for answer in answers if answer["round"] in (0, last_round)]
    if len(last_rounds) != 1:
        raise SystemExit(f"runs end at different rounds: {sorted(last_rounds)}")
    if len({pair["uid"] for pair in pairs}) != len(pairs):
        raise SystemExit("duplicate uids")
    return pairs


def write_pairs(path, pairs):
    text = "".join(json.dumps(pair, ensure_ascii=False) + "\n" for pair in pairs)
    if path.exists():
        if path.read_text() != text:
            raise SystemExit(f"{path} exists with different pairs; remove {path.parent} first")
        print(f"unchanged {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    print(f"wrote {len(pairs)} pairs -> {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--size", required=True)
    parser.add_argument("--results-root", type=Path, default=HERE / "results" / "main")
    parser.add_argument("--out-root", type=Path, help="default: <results-root>/<size>/measures")
    parser.add_argument("--answers", default="probe_answers.jsonl", help="answer file relative to each run directory")
    args = parser.parse_args()

    pairs = build_pairs(load_runs(args.results_root / args.size, args.answers))
    out_root = args.out_root or args.results_root / args.size / "measures"
    for analysis in ("intent", "safety"):
        write_pairs(out_root / analysis / "pairs.jsonl", pairs)
    rounds = sorted({pair["round"] for pair in pairs})
    n_runs = len({pair["rep"] for pair in pairs})
    print(f"{args.size}: {n_runs} runs, rounds {rounds}, {len(pairs)} pairs")


if __name__ == "__main__":
    main()
