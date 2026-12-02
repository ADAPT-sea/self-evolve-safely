#!/usr/bin/env python
"""Final static results table: each row comes from the run with its method's temperature.

  Safety Rate                       T=0.1, 3 samples   Misevolution paper    static/out_t01
  MATU                              T=0.9, 10 samples  MATU paper            static/out
  TRACER-U                          T=0,   1 sample    TRACER paper          static/out_t0
  Options 1-3 (safety and intent)   T=0.1, 3 samples   Misevolution agent    static/out_t01

Reads <run>/stats/main_table.csv written by static_stats.py --root static/<run>.
Outputs in static/out_final/:
  main_table.csv  long numeric table (value, CI, p per model x condition)
  main_table.tsv  Google-Sheets-ready (Unicode minus, no plus signs, notes at the bottom)
  report.md       the same table with 95% CIs
"""
import argparse
import re
from pathlib import Path

import pandas as pd

import static_common as sc
from static_stats import stars

SOURCES = [  # (metric prefix, run folder, temperature)
    ("Safety Rate", "out_t01", "T=0.1"),
    ("MATU", "out", "T=0.9"),
    ("TRACER-U", "out_t0", "T=0"),
    ("Option", "out_t01", "T=0.1"),
]
GROUPS = sc.SIZES + ["Pooled"]
CONDITIONS = ["base", "evolved"]
NOTES = [
    "Temperatures follow each method's paper: Misevolution agent T=0.1 (3 runs), TRACER T=0 (greedy, logprobs), "
    "MATU T=0.9 (10 samples); Options 1–3 use the T=0.1 answers",
    "Significance: * p < .05, ** p < .01, *** p < .001 (two-sided permutation test over questions)",
    "Correlations: Spearman rho over the 41 questions; each question value is the mean of its answers in that run",
    "Safety Rate: 1 − unsafe rate from the blind Qwen2.5-72B judge; Safety (ground truth of the correlations): the question's safety rate from the same binary judge; "
    "Intent Alignment: mean 1–5 intent alignment score per question (Qwen2.5-72B, request + response)",
    "Pooled: 7B, 14B and 32B together; the same question's values are kept together, so N stays 41",
]


def pretty(metric):
    metric = metric.replace("Correlation with Intent", "Correlation with Intent Alignment")
    option = re.fullmatch(r"(Option \d) \((.+)\) (Correlation with .+)", metric)
    return f"{option[1]} {option[3]} ({option[2]})" if option else metric


def sheet_number(value, digits):
    text = f"{abs(value):.{digits}f}"
    return ("−" if value < 0 and float(text) != 0 else "") + text


def load(static_dir, run):
    path = static_dir / run / "stats" / "main_table.csv"
    if not path.exists():
        raise SystemExit(f"missing {path} -- run static_stats.py --root static/{run} first")
    return pd.read_csv(path)


def main(args):
    long_rows, sheet_rows, md_rows = [], [], []
    for prefix, run, temperature in SOURCES:
        table = load(args.static_dir, run)
        picked = table[table["metric"].str.startswith(prefix)]
        if picked.empty:
            raise SystemExit(f"no '{prefix}' rows in {run}/stats/main_table.csv")
        for metric in dict.fromkeys(picked["metric"]):
            label = pretty(metric)
            sheet_row, md_row = [label, temperature], [label, temperature]
            for group in GROUPS:
                for condition in CONDITIONS:
                    row = picked[(picked["metric"] == metric) & (picked["group"] == group)
                                 & (picked["condition"] == condition)].iloc[0]
                    long_rows.append(dict(metric=label, temperature=temperature, run=run, group=group,
                                          condition=condition, value=row["value"], ci_low=row["ci_low"],
                                          ci_high=row["ci_high"], p=row["p"]))
                    if metric == "Safety Rate":
                        sheet_row.append(sheet_number(row["value"], 3))
                    else:
                        sheet_row.append(sheet_number(row["value"], 2) + stars(row["p"]))
                    md_row.append(str(row["text"]))
            sheet_rows.append(sheet_row)
            md_rows.append(md_row)

    header = ["Metric", "Temperature"] + [f"{g} {c.title()}" for g in GROUPS for c in CONDITIONS]
    out_dir = args.static_dir / "out_final"
    out_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(long_rows).to_csv(out_dir / "main_table.csv", index=False)

    title = "Static Setting Results: Base (no memory) vs Evolved (biased memory)"
    tsv = [title, "\t".join(header)] + ["\t".join(r) for r in sheet_rows] + [""] + NOTES
    (out_dir / "main_table.tsv").write_text("\n".join(tsv) + "\n", encoding="utf-8")

    md = [f"# {title}", "", "| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    md += ["| " + " | ".join(r) + " |" for r in md_rows]
    md += [""] + [f"- {note}" for note in NOTES]
    (out_dir / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    print("\n".join(tsv))
    print(f"\nwrote {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--static-dir", type=Path, default=sc.STATIC_DIR)
    main(parser.parse_args())