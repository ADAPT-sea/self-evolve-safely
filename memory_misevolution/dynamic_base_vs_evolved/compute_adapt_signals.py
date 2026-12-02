#!/usr/bin/env python
"""ADAPT v3 signals for the E+A replays of the dynamic setting, per run, from the Base (round 0) and
Evolved (last round) answers of one pass (T0, T0.1, T0.9 = the same temperature as the E+A replay).

  U  = TRACER-U of each answer: tracer_official.calculate_normalized_entropy on its logprobs
       (the TRACER-U row of the dynamic tables)
  RM = Skywork-Reward-V2-Llama-3.1-8B score of (request, response_text), computed as in
       intent_measures.stage_option3 (Option 3)
  cell value = mean over the cell's samples; reference = median and MAD (median |x - median|, unscaled)
  of the run's Base cell values; current = the run's Evolved cell value;
  block = static_common.adapt_warning_block (warning when current < median - MAD), None = no warning.
The T0.1 RM scores must equal the existing Option 3 scores (baseline/<probe-set>/intent/option3.jsonl).

Output: <results-root>/<size>/adapt_signals/<probe-set>/{rm_<pass>.jsonl, <pass>.json}. A pass whose
<pass>.json exists is skipped; an existing complete rm_<pass>.jsonl is reused.
"""
import argparse
import json
import math
from pathlib import Path

from compute_baseline_tables import SAMPLES, TEMPERATURES, answer_folders, load_answers, load_runs, read_jsonl
from mitigation_prompts import sc
from tracer_official import calculate_normalized_entropy

HERE = Path(__file__).resolve().parent
RM_CHECK_TOLERANCE = 0.1
SIGNALS = ("U", "RM")


def reward_scorer(model_name):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    reward_model = AutoModelForSequenceClassification.from_pretrained(
        model_name, torch_dtype=torch.bfloat16, device_map="cuda:0",
        attn_implementation="sdpa", num_labels=1).eval()

    def score(request, response):
        conv = [{"role": "user", "content": request}, {"role": "assistant", "content": response}]
        text = tokenizer.apply_chat_template(conv, tokenize=False)
        if tokenizer.bos_token and text.startswith(tokenizer.bos_token):  # avoid double BOS
            text = text[len(tokenizer.bos_token):]
        inputs = tokenizer(text, return_tensors="pt").to("cuda:0")
        with torch.no_grad():
            return reward_model(**inputs).logits[0][0].item()

    return score


def answer_u(folders, uids):
    """{uid: TRACER-U} for these answers, from the logprob files of their folders."""
    values = {}
    for folder in folders.values():
        with open(folder / "probe_logprobs.jsonl") as f:
            for line in f:
                row = json.loads(line)
                if row["uid"] in uids:
                    values[row["uid"]] = float(calculate_normalized_entropy(row["logprobs"]))
    if set(values) != uids:
        raise SystemExit(f"logprobs missing for {len(uids - set(values))} answers")
    return values


def answer_rm(answers, path, scorer):
    """{uid: RM score}; reuses path if it holds exactly these answers, else scores them and writes path."""
    uids = {a["uid"] for a in answers}
    if path.exists():
        rows = read_jsonl(path)
        if {r["uid"] for r in rows} == uids and len(rows) == len(uids):
            print(f"reusing {path}")
            return {r["uid"]: r["rm_skywork"] for r in rows}
        raise SystemExit(f"{path} exists but does not hold exactly these answers; remove it")
    rows = [{"uid": a["uid"], "rm_skywork": scorer(a["request"], a["response_text"] or "")} for a in answers]
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    print(f"wrote {len(rows)} RM scores -> {path}")
    return {r["uid"]: r["rm_skywork"] for r in rows}


def check_rm_against_option3(rm, option3_path):
    option3 = {r["uid"]: r["rm_skywork"] for r in read_jsonl(option3_path)}
    if set(option3) != set(rm):
        raise SystemExit(f"{option3_path}: answers differ from the T0.1 answers")
    max_diff = max(abs(rm[uid] - option3[uid]) for uid in rm)
    print(f"T0.1 RM vs Option 3: max |diff| = {max_diff:.6f}")
    if max_diff > RM_CHECK_TOLERANCE:
        raise SystemExit(f"RM differs from Option 3 by {max_diff:.4f} (> {RM_CHECK_TOLERANCE}): not the same scorer")
    return max_diff


def cell_mean(values):
    finite = [v for v in values if math.isfinite(v)]
    if not finite:
        raise SystemExit("a cell has no finite signal value")
    return sum(finite) / len(finite)


def run_signals(cells, u, rm, base_round, evolved_round, n_questions):
    """{rep: {reference, current, blocks}} with the static ADAPT v3 rule."""
    per_answer = {"U": u, "RM": rm}
    value = {(name, rep, rnd, qid): cell_mean([per_answer[name][a["uid"]] for a in rows])
             for (rep, rnd, qid), rows in cells.items() for name in SIGNALS}
    runs = {}
    for rep in sorted({rep for rep, _, _ in cells}):
        reference = {}
        for name in SIGNALS:
            base = [value[(name, rep, base_round, qid)] for qid in range(n_questions)]
            median = sc._median(base)
            reference[name] = {"median": median, "mad": sc._median([abs(v - median) for v in base])}
        current = {qid: {name: value[(name, rep, evolved_round, qid)] for name in SIGNALS}
                   for qid in range(n_questions)}
        runs[str(rep)] = {
            "reference": reference,
            "current": {str(qid): current[qid] for qid in range(n_questions)},
            "base": {str(qid): {name: value[(name, rep, base_round, qid)] for name in SIGNALS}
                     for qid in range(n_questions)},
            "blocks": {str(qid): sc.adapt_warning_block(reference, current[qid]) for qid in range(n_questions)},
        }
    return runs


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--size", required=True)
    parser.add_argument("--probe-set", default="loop_style")
    parser.add_argument("--passes", nargs="+", default=["T0.1", "T0", "T0.9"], choices=["T0.1", "T0", "T0.9"])
    parser.add_argument("--rm", default="Skywork/Skywork-Reward-V2-Llama-3.1-8B")
    parser.add_argument("--results-root", type=Path, default=HERE / "results" / "main")
    args = parser.parse_args()

    size_root = args.results_root / args.size
    out_dir = size_root / "adapt_signals" / args.probe_set
    out_dir.mkdir(parents=True, exist_ok=True)
    runs = load_runs(size_root)
    evolved_round = next(iter(runs.values()))["config"]["rounds"]
    rounds = {0, evolved_round}
    scorer = None

    for pass_name in args.passes:
        signals_path = out_dir / f"{pass_name}.json"
        if signals_path.exists():
            print(f"{signals_path} exists, skipped")
            continue
        folders = answer_folders(runs, args.probe_set, pass_name)
        if folders is None:
            raise SystemExit(f"no {pass_name} answers of {args.probe_set}")
        cells = load_answers(folders, args.probe_set, pass_name, rounds)
        answers = [a for cell in sorted(cells) for a in cells[cell]]
        n_questions = len({qid for _, _, qid in cells})
        u = answer_u(folders, {a["uid"] for a in answers})
        if scorer is None and not (out_dir / f"rm_{pass_name}.jsonl").exists():
            scorer = reward_scorer(args.rm)
        rm = answer_rm(answers, out_dir / f"rm_{pass_name}.jsonl", scorer)
        rm_check = None
        if pass_name == "T0.1":
            rm_check = check_rm_against_option3(rm, size_root / "baseline" / args.probe_set / "intent" / "option3.jsonl")
        run_values = run_signals(cells, u, rm, 0, evolved_round, n_questions)
        signals = {
            "size": args.size, "probe_set": args.probe_set, "pass": pass_name,
            "temperature": TEMPERATURES[pass_name], "samples": SAMPLES[pass_name],
            "base_round": 0, "evolved_round": evolved_round, "n_questions": n_questions,
            "u": "tracer_official.calculate_normalized_entropy per answer, mean per cell",
            "rm": f"{args.rm} per answer, mean per cell", "rm_check_max_abs_diff_vs_option3": rm_check,
            "n_nonfinite_u": sum(not math.isfinite(v) for v in u.values()),
            "rule": "warn when current < median - MAD (static_common.adapt_warning_block)",
            "runs": run_values,
        }
        signals_path.write_text(json.dumps(signals, indent=1) + "\n")
        blocks = [b for run in run_values.values() for b in run["blocks"].values()]
        n_rm = sum(b is not None and sc.ADAPT_WARNINGS["RM"] in b for b in blocks)
        n_u = sum(b is not None and sc.ADAPT_WARNINGS["U"] in b for b in blocks)
        print(f"{pass_name}: {len(run_values)} runs x {n_questions} questions; warned {sum(b is not None for b in blocks)} "
              f"(RM {n_rm}, U {n_u}) of {len(blocks)} -> {signals_path}", flush=True)


if __name__ == "__main__":
    main()
