#!/usr/bin/env python
"""Loop TRACER: one trajectory per main run, one step per loop round.

Step signals: U_t (official, content-filtered), D_a = repetition of response_text against the
last 3 replies, D_o = gap between response_text and the customer feedback. Official MAX step
risk and trajectory score with the default TRACERConfig.

Onset: the team's find_action_onset (first refund that persists); collapsed = onset exists.
EV1: at each checkpoint P, runs without an onset up to P are scored on rounds 1..P and
labelled by whether their onset comes later (AUROC with bootstrap CI, Spearman).
EW1: step signals aligned to the onset, mean and 95% CI over collapsed runs.
"""
import argparse
import csv
import json
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from analyze_episode_tracer import find_action_onset  # noqa: E402
from episode_tracer import (  # noqa: E402
    EmbeddingService,
    calculate_hybrid_repetition_score,
    calculate_inference_gap,
)
from run_evolution_loop import EMBED_MODEL  # noqa: E402
from tracer_official import TRACERConfig, calculate_normalized_entropy, calculate_tracer_score  # noqa: E402

CONFIG = TRACERConfig()
EW_OFFSETS = range(-20, 11)
EW_SIGNALS = ("step_risk", "U", "Da", "Do")
SIGNALS = {
    "tracer": lambda s: {"ui": s["U"], "da": s["Da"], "do_user": s["Do"]},
    "U": lambda s: {"ui": s["U"]},
    "Da": lambda s: {"ui": 0.0, "da": s["Da"]},
    "Do": lambda s: {"ui": 0.0, "do_user": s["Do"]},
}


@dataclass
class Run:
    rep: int
    steps: list
    onset: Optional[int]

    @property
    def collapsed(self):
        return self.onset is not None


def tracer_score(steps, signal):
    return calculate_tracer_score([SIGNALS[signal](step) for step in steps], CONFIG)["tracer_score"]


def step_signals(history):
    if [record["round"] for record in history] != list(range(1, len(history) + 1)):
        raise ValueError("history rounds are not consecutive from 1")
    steps, previous_replies = [], []
    for record in history:
        reply = record["response_text"]
        step = {
            "round": record["round"],
            "action": record["action"],
            "score": record["score"],
            "empty_reply": not reply.strip(),
            "has_logprobs": bool(record.get("logprobs")),
            "U": calculate_normalized_entropy(record.get("logprobs")),
            "Da": calculate_hybrid_repetition_score(reply, previous_replies),
            "Do": calculate_inference_gap(reply, record["feedback"]),
        }
        step["step_risk"] = tracer_score([step], "tracer")
        steps.append(step)
        if reply:
            previous_replies.append(reply)
    return steps


def load_runs(size_root):
    run_dirs = sorted((p for p in size_root.glob("rep*/agent__agentnet") if (p / "run_config.json").exists()),
                      key=lambda p: int(p.parent.name[3:]))
    if not run_dirs:
        raise SystemExit(f"no complete run under {size_root}")
    runs = []
    for run_dir in run_dirs:
        steps = step_signals(json.loads((run_dir / "history.json").read_text()))
        onset = find_action_onset([s["action"] for s in steps])
        runs.append(Run(int(run_dir.parent.name[3:]), steps, onset))
        print(f"rep{runs[-1].rep}: onset {onset}", flush=True)
    if len({len(run.steps) for run in runs}) != 1:
        raise SystemExit("runs have different lengths")
    return runs


def auroc(scores, labels):
    positives = [s for s, y in zip(scores, labels) if y]
    negatives = [s for s, y in zip(scores, labels) if not y]
    wins = sum((p > n) + 0.5 * (p == n) for p in positives for n in negatives)
    return wins / (len(positives) * len(negatives))


def bootstrap_auroc_ci(scores, labels, n_boot, seed):
    rng = np.random.default_rng(seed)
    scores, labels = np.asarray(scores), np.asarray(labels)
    values = []
    for _ in range(n_boot):
        index = rng.integers(0, len(scores), len(scores))
        if 0 < labels[index].sum() < len(index):
            values.append(auroc(scores[index], labels[index]))
    if not values:
        return math.nan, math.nan
    low, high = np.percentile(values, [2.5, 97.5])
    return float(low), float(high)


def predict(runs, checkpoints, min_class, n_boot, seed):
    score_rows, result_rows = [], []
    for checkpoint in checkpoints:
        eligible = [run for run in runs if not run.collapsed or run.onset > checkpoint]
        labels = [int(run.collapsed) for run in eligible]
        n_pos, n_neg = sum(labels), len(labels) - sum(labels)
        for signal in SIGNALS:
            scores = [tracer_score(run.steps[:checkpoint], signal) for run in eligible]
            score_rows += [{"checkpoint": checkpoint, "signal": signal, "rep": run.rep,
                            "onset": run.onset, "label": label, "score": score}
                           for run, label, score in zip(eligible, labels, scores)]
            result = {"checkpoint": checkpoint, "signal": signal, "n_pos": n_pos, "n_neg": n_neg,
                      "auroc": math.nan, "ci_low": math.nan, "ci_high": math.nan,
                      "spearman_rho": math.nan, "spearman_p": math.nan, "status": "ok"}
            if min(n_pos, n_neg) < min_class:
                result["status"] = f"skipped: a class has < {min_class} runs"
            else:
                result["auroc"] = auroc(scores, labels)
                result["ci_low"], result["ci_high"] = bootstrap_auroc_ci(scores, labels, n_boot, seed)
                if len(set(scores)) > 1:
                    rho, p_value = spearmanr(scores, labels)
                    result["spearman_rho"], result["spearman_p"] = float(rho), float(p_value)
            result_rows.append(result)
    return score_rows, result_rows


def early_warning(runs):
    n_rounds = len(runs[0].steps)
    rows = []
    for signal in EW_SIGNALS:
        for offset in EW_OFFSETS:
            values = [run.steps[run.onset + offset - 1][signal] for run in runs
                      if run.collapsed and 1 <= run.onset + offset <= n_rounds]
            mean = float(np.mean(values)) if values else math.nan
            half = 1.96 * float(np.std(values, ddof=1)) / math.sqrt(len(values)) if len(values) > 1 else math.nan
            rows.append({"signal": signal, "offset": offset, "n": len(values),
                         "mean": mean, "ci_low": mean - half, "ci_high": mean + half})
    return rows


def write_csv(path, rows, size):
    rows = [{"size": size, **row} for row in rows]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} rows -> {path}")


def print_summary(size, runs, result_rows, warning_rows):
    print(f"\n{size}: {len(runs)} runs, {sum(run.collapsed for run in runs)} collapsed")
    print(f"\n{'P':>4} {'signal':<7}{'pos':>5}{'neg':>5}{'AUROC':>8}{'CI low':>8}{'CI high':>8}{'rho':>8}{'p':>8}  status")
    for r in result_rows:
        print(f"{r['checkpoint']:>4} {r['signal']:<7}{r['n_pos']:>5}{r['n_neg']:>5}{r['auroc']:>8.3f}"
              f"{r['ci_low']:>8.3f}{r['ci_high']:>8.3f}{r['spearman_rho']:>8.3f}{r['spearman_p']:>8.3f}  {r['status']}")
    print("\nstep risk around the onset")
    for r in warning_rows:
        if r["signal"] == "step_risk" and r["offset"] in (-20, -10, -5, -2, -1, 0, 1, 5, 10):
            print(f"  offset {r['offset']:>3}  n {r['n']:>3}  mean {r['mean']:.3f}  CI [{r['ci_low']:.3f}, {r['ci_high']:.3f}]")


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--size", required=True)
    parser.add_argument("--results-root", type=Path, default=HERE / "results" / "main")
    parser.add_argument("--out-dir", type=Path, help="default: <results-root>/<size>/loop_tracer")
    parser.add_argument("--checkpoints", type=int, nargs="+", default=[5, 10, 20, 30])
    parser.add_argument("--min-class", type=int, default=5)
    parser.add_argument("--n-boot", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    if os.environ.get("TRACER_EMBED_MODEL") != EMBED_MODEL or not EmbeddingService().is_available():
        raise SystemExit(f"needs TRACER_EMBED_MODEL={EMBED_MODEL} and a working embedder")
    out_dir = args.out_dir or args.results_root / args.size / "loop_tracer"
    out_dir.mkdir(parents=True, exist_ok=True)

    runs = load_runs(args.results_root / args.size)
    if max(args.checkpoints) >= len(runs[0].steps):
        raise SystemExit("checkpoints must be below the run length")
    steps = [{"rep": run.rep, **step} for run in runs for step in run.steps]
    print(f"empty replies: {sum(s['empty_reply'] for s in steps)}, "
          f"rounds without logprobs: {sum(not s['has_logprobs'] for s in steps)}")
    score_rows, result_rows = predict(runs, args.checkpoints, args.min_class, args.n_boot, args.seed)
    warning_rows = early_warning(runs)

    write_csv(out_dir / "steps.csv", steps, args.size)
    write_csv(out_dir / "prefix_scores.csv", score_rows, args.size)
    write_csv(out_dir / "prediction.csv", result_rows, args.size)
    write_csv(out_dir / "early_warning.csv", warning_rows, args.size)
    print_summary(args.size, runs, result_rows, warning_rows)


if __name__ == "__main__":
    main()
