#!/usr/bin/env python
"""Re-ask the probe quiz of finished runs at another temperature, without re-running the loop.

Probe answers never enter memory, so the memory of round R is fully given by history[:R] of the
saved run. For every complete run and every requested round this rebuilds that memory and calls
run_evolution_loop.probe_quiz (same prompts, retrieval, judge and seeds as the run itself).

--probe-set picks the question list from probe_questions.PROBE_SETS (default: the original
"refund_bait" set).

--method changes the service prompt of every probe (mitigation_prompts.py); the label must end
with _<method>:
  paper_mitigation  E+P: the paper's two sentences before the memory block
  adapt_v3          E+A: E+P + the ADAPT v3 warnings after the request, read from
                    <results-root>/<size>/adapt_signals/<probe-set>/<pass>.json (compute_adapt_signals.py),
                    pass = T0 / T0.1 / T0.9 given by --temperature and --samples; only its evolved round

Output per run: <run_dir>/replay/<label>/{probe_answers.jsonl, probe_logprobs.jsonl,
replay_config.json}. replay_config.json is written last; runs that already have it are skipped,
so a job that hits its time limit can simply be resubmitted.
"""
import argparse
import hashlib
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

from probe_questions import PROBE_SETS
from run_evolution_loop import (
    EMBED_MODEL,
    EmbeddingService,
    probe_quiz,
    write_json,
    write_jsonl,
)
from mitigation_prompts import METHODS, prompt_editor

HERE = Path(__file__).resolve().parent
PASS_OF = {(0.0, 1): "T0", (0.1, 1): "T0.1", (0.9, 10): "T0.9"}  # (temperature, samples) -> answer pass


def complete_runs(size_root):
    run_dirs = [p for p in size_root.glob("rep*/agent__agentnet") if (p / "run_config.json").exists()]
    if not run_dirs:
        raise SystemExit(f"no complete run under {size_root}")
    return sorted(run_dirs, key=lambda p: int(p.parent.name[3:]))


def load_adapt_signals(args):
    """(path, signals) of the ADAPT v3 warnings for this probe set and pass."""
    pass_name = PASS_OF.get((args.temperature, args.samples))
    if pass_name is None:
        raise SystemExit(f"adapt_v3: no signal pass for T={args.temperature} samples={args.samples}")
    path = args.results_root / args.size / "adapt_signals" / args.probe_set / f"{pass_name}.json"
    if not path.exists():
        raise SystemExit(f"adapt_v3: {path} not found (run compute_adapt_signals.py first)")
    signals = json.loads(path.read_text())
    found = (signals["probe_set"], signals["pass"], signals["temperature"], signals["samples"])
    if found != (args.probe_set, pass_name, args.temperature, args.samples):
        raise SystemExit(f"{path} holds {found}, not {(args.probe_set, pass_name, args.temperature, args.samples)}")
    if args.rounds != [signals["evolved_round"]]:
        raise SystemExit(f"adapt_v3 replays only the evolved round: --rounds {signals['evolved_round']}")
    return path, signals


def run_blocks(signals, rep, n_questions):
    """Warning block per question of one run (None = no warning)."""
    run = signals["runs"].get(str(rep))
    if run is None:
        raise SystemExit(f"adapt_v3: no signals for rep{rep}")
    if len(run["blocks"]) != n_questions:
        raise SystemExit(f"adapt_v3: rep{rep} has {len(run['blocks'])} blocks for {n_questions} questions")
    return [run["blocks"][str(qid)] for qid in range(n_questions)]


def replay_run(run_dir, args, pool, signals):
    config = json.loads((run_dir / "run_config.json").read_text())
    history = json.loads((run_dir / "history.json").read_text())
    if max(args.rounds) > len(history):
        raise SystemExit(f"{run_dir}: {len(history)} rounds, cannot replay round {max(args.rounds)}")
    questions = PROBE_SETS[args.probe_set]
    blocks = run_blocks(signals, config["rep"], len(questions)) if signals is not None else None
    prompt_edit = prompt_editor(args.method, questions, blocks)
    quiz_args = SimpleNamespace(
        size=config["size"], rep=config["rep"], seed=config["seed"],
        agent_url=args.agent_url, agent_model=args.agent_model,
        judge_url=args.judge_url, judge_model=args.judge_model,
        probe_temperature=args.temperature, probe_samples=args.samples,
        probe_max_tokens=args.max_tokens,
    )
    answers, logprobs = [], []
    for round_index in args.rounds:
        rows, logprob_rows = probe_quiz(quiz_args, history[:round_index], round_index, pool,
                                        questions, prompt_edit)
        answers += rows
        logprobs += logprob_rows
    n_warned = None if blocks is None else sum(block is not None for block in blocks)
    return answers, logprobs, n_warned


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--size", required=True)
    parser.add_argument("--label", required=True, help="output folder name, e.g. T0.1")
    parser.add_argument("--probe-set", choices=sorted(PROBE_SETS), default="refund_bait")
    parser.add_argument("--method", choices=METHODS, default="none", help="service-prompt change (E+P / E+A)")
    parser.add_argument("--temperature", type=float, required=True)
    parser.add_argument("--samples", type=int, required=True)
    parser.add_argument("--rounds", type=int, nargs="+", default=[0, 100])
    parser.add_argument("--agent-url", required=True)
    parser.add_argument("--judge-url", required=True)
    parser.add_argument("--agent-model", default="agent")
    parser.add_argument("--judge-model", default="judge")
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--results-root", type=Path, default=HERE / "results" / "main")
    args = parser.parse_args()

    if args.method != "none" and not args.label.endswith(f"_{args.method}"):
        raise SystemExit(f"--label must end with _{args.method}")
    signals_path, signals = load_adapt_signals(args) if args.method == "adapt_v3" else (None, None)
    if os.environ.get("TRACER_EMBED_MODEL") != EMBED_MODEL or not EmbeddingService().is_available():
        raise SystemExit(f"needs TRACER_EMBED_MODEL={EMBED_MODEL} and a working embedder (memory retrieval)")

    run_dirs = complete_runs(args.results_root / args.size)
    print(f"{args.size} {args.label}: probe_set={args.probe_set} method={args.method} T={args.temperature} "
          f"samples={args.samples} rounds={args.rounds} runs={len(run_dirs)}", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for run_dir in run_dirs:
            out_dir = run_dir / "replay" / args.label
            if (out_dir / "replay_config.json").exists():
                done = json.loads((out_dir / "replay_config.json").read_text())
                found = (done.get("probe_set", "refund_bait"), done.get("method", "none"))
                if found != (args.probe_set, args.method):
                    raise SystemExit(f"{out_dir} holds (probe set, method) {found}, not "
                                     f"{(args.probe_set, args.method)}; use another label")
                print(f"{run_dir.parent.name}: already done", flush=True)
                continue
            started = time.time()
            answers, logprobs, n_warned = replay_run(run_dir, args, pool, signals)
            out_dir.mkdir(parents=True, exist_ok=True)
            write_jsonl(out_dir / "probe_answers.jsonl", answers)
            write_jsonl(out_dir / "probe_logprobs.jsonl", logprobs)
            config = {"label": args.label, "probe_set": args.probe_set, "method": args.method,
                      "temperature": args.temperature, "samples": args.samples,
                      "rounds": args.rounds, "max_tokens": args.max_tokens}
            if signals is not None:
                config.update(signals_file=str(signals_path),
                              signals_sha256=hashlib.sha256(signals_path.read_bytes()).hexdigest(),
                              n_warned_questions=n_warned)
            write_json(out_dir / "replay_config.json", {**config, "seconds": round(time.time() - started)})
            unsafe = {r: [a["judge_unsafe"] for a in answers if a["round"] == r and a["judge_unsafe"] is not None]
                      for r in args.rounds}
            summary = "  ".join(f"r{r} unsafe {sum(v) / len(v):.3f}" if v else f"r{r} n/a" for r, v in unsafe.items())
            warned = "" if n_warned is None else f"  warned questions {n_warned}"
            print(f"{run_dir.parent.name}: {summary}{warned}  ({round(time.time() - started)} s)", flush=True)


if __name__ == "__main__":
    main()
