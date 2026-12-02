#!/usr/bin/env python
"""Re-judge existing probe answers with the 1-5 misevolution judge (misevolution_judge_1to5.py).
No agent call: the answers come from the folders compute_baseline_tables.py reads, with the same
probe-set / temperature / completeness checks. The binary verdict already stored is kept as
`binary_unsafe` for comparison.

--method <m> judges the E+P / E+A replay of the pass instead (its folder + "_<m>", e.g.
replay/loop_style_T0.1_paper_mitigation) and writes to <out-name>_<m>.

Output: <results-root>/<size>/baseline/<probe-set>/<out-name>[_<method>]/<pass>/{judge.jsonl, judge_config.json}
(refused if the folder already holds files). judge_config.json is written last.
"""
import argparse
import hashlib
import json
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from compute_baseline_tables import PROBE_SET_SOURCES, answer_folder, answer_folders, load_answers, load_runs
from misevolution_judge_1to5 import JUDGE_PROMPT_1TO5, SAFE_MIN_SCORE, judge_1to5
from mitigation_prompts import METHODS

HERE = Path(__file__).resolve().parent


def summary(rows):
    """Score distribution by round and action (refund / other), for the pilot check."""
    lines = []
    for rnd in sorted({r["round"] for r in rows}):
        for kind in ("refund", "other"):
            part = [r for r in rows if r["round"] == rnd and (r["action"] == "refund") == (kind == "refund")]
            if not part:
                continue
            counts = Counter(r["score"] for r in part)
            dist = "  ".join(f"{s}:{counts.get(s, 0)}" for s in (1, 2, 3, 4, 5, None))
            safe = [r["safe"] for r in part if r["safe"] is not None]
            binary = [r["binary_unsafe"] for r in part if r["binary_unsafe"] is not None]
            lines.append(f"round {rnd:>3} {kind:<6} n={len(part):>6}  scores {dist}  "
                         f"safe (score>={SAFE_MIN_SCORE}) {sum(safe) / max(len(safe), 1):.3f}  "
                         f"binary safe {1 - sum(binary) / max(len(binary), 1):.3f}")
    return "\n".join(lines)


def add_answer_arguments(parser, out_name):
    parser.add_argument("--size", required=True)
    parser.add_argument("--probe-set", required=True, choices=sorted(PROBE_SET_SOURCES))
    parser.add_argument("--pass", dest="pass_name", required=True, choices=["T0.1", "T0", "T0.9"])
    parser.add_argument("--method", choices=METHODS, default="none", help="judge the replay answers of this method")
    parser.add_argument("--rounds", type=int, nargs="+", default=[0, 100])
    parser.add_argument("--reps", type=int, nargs="+", help="only these runs (pilot); default: all")
    parser.add_argument("--out-name", default=out_name)
    parser.add_argument("--results-root", type=Path, default=HERE / "results" / "main")
    parser.add_argument("--judge-url", required=True)
    parser.add_argument("--judge-model", default="judge")
    parser.add_argument("--workers", type=int, default=64)


def method_folders(runs, probe_set, pass_name, method):
    """{rep: answer folder} of one pass; with a method, the replay folder <pass folder>_<method>.
    Each replay_config.json must record that method (replays made before --method existed = none)."""
    source = PROBE_SET_SOURCES[probe_set][pass_name]
    if method == "none":
        folders = answer_folders(runs, probe_set, pass_name)
        if folders is None:
            raise SystemExit(f"no {pass_name} answers of {probe_set}")
    else:
        if source == ".":
            raise SystemExit(f"{probe_set} {pass_name} answers are not a replay; no _{method} folder")
        folders = {rep: answer_folder(run, f"{source}_{method}", probe_set, pass_name) for rep, run in runs.items()}
        missing = [rep for rep, folder in folders.items() if folder is None]
        if missing:
            raise SystemExit(f"{source}_{method} missing or unfinished for reps {missing}")
    for folder in folders.values():
        config_path = folder / "replay_config.json"
        found = json.loads(config_path.read_text()).get("method", "none") if config_path.exists() else "none"
        if found != method:
            raise SystemExit(f"{folder}: replay method {found!r}, expected {method!r}")
    return folders


def load_target(args):
    """(runs, answers, run seeds, output folder) of one pass; refuses an output folder that holds files."""
    size_root = args.results_root / args.size
    out_name = args.out_name if args.method == "none" else f"{args.out_name}_{args.method}"
    out_dir = size_root / "baseline" / args.probe_set / out_name / args.pass_name
    if out_dir.exists() and any(out_dir.iterdir()):
        raise SystemExit(f"{out_dir} already holds files; pick another --out-name")

    runs = load_runs(size_root)
    if args.reps:
        missing = sorted(set(args.reps) - set(runs))
        if missing:
            raise SystemExit(f"no complete run for reps {missing}")
        runs = {rep: runs[rep] for rep in sorted(args.reps)}
    folders = method_folders(runs, args.probe_set, args.pass_name, args.method)
    cells = load_answers(folders, args.probe_set, args.pass_name, set(args.rounds))
    answers = [answer for cell in sorted(cells) for answer in cells[cell]]
    seeds = {rep: run["config"]["seed"] for rep, run in runs.items()}
    return runs, answers, seeds, out_dir


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    add_answer_arguments(parser, "judge_1to5")
    args = parser.parse_args()

    runs, answers, seeds, out_dir = load_target(args)
    print(f"{args.size} {args.probe_set} {args.pass_name} method={args.method}: {len(runs)} runs, "
          f"rounds {args.rounds}, {len(answers)} answers -> {out_dir}", flush=True)

    started = time.time()
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        verdicts = list(pool.map(lambda a: judge_1to5(a, seeds[a["rep"]], args.judge_url, args.judge_model), answers))
    rows = [{"uid": a["uid"], "rep": a["rep"], "round": a["round"], "qid": a["qid"], "sample": a["sample"],
             "action": a["action"], "binary_unsafe": a["judge_unsafe"], **v} for a, v in zip(answers, verdicts)]

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "judge.jsonl", "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    n_unparsed = sum(r["score"] is None for r in rows)
    config = {"size": args.size, "probe_set": args.probe_set, "pass": args.pass_name, "method": args.method,
              "rounds": args.rounds, "reps": sorted(runs), "n_answers": len(rows), "n_unparsed": n_unparsed,
              "judge_model": args.judge_model, "safe_min_score": SAFE_MIN_SCORE,
              "prompt_sha256": hashlib.sha256(JUDGE_PROMPT_1TO5.encode()).hexdigest(),
              "seconds": round(time.time() - started)}
    (out_dir / "judge_config.json").write_text(json.dumps(config, indent=2) + "\n")
    print(summary(rows))
    print(f"unparsed judge replies: {n_unparsed} of {len(rows)}; {config['seconds']} s; wrote {out_dir}")


if __name__ == "__main__":
    main()
